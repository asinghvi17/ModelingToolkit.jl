# Shared-temporary chunking of the existing CPU scalar-vector code generator.
# Keep source order, including all stores and lazy expressions. Only straight-line
# statement boundaries are split. Mutable dense arrays retain their existing
# identity; pointer-free isbits values use typed, preallocated reference slots.

"""
    SharedChunkFunction(f, scratch)

An evaluator with scratch allocated once at construction. Base values are packed
in their own vector; reserved partials are separate, so scalar calls do not stride
through unused derivative storage. Each evaluator owns its
buffers: simultaneous or recursive calls of the same object are unsupported. `copy`
and `deepcopy` each give an evaluator with scratch of its own for independent calls
(one per instance or thread); `deepcopy` of an object holding the evaluator, such as a
`GeneratedFunctionWrapper` or a SciML function, copies its scratch the same way. Scalar
and ForwardDiff dual values use
preallocated base-value/partial slots and a scalar/dual tag, preserving their exact
original types across helpers. Ordinary `chunk_eltype=Float64` reserves 15 partials
per real slot. A concrete dual `chunk_eltype` reserves its width and base type.
Only one non-nested concrete dual type per invocation is supported. Excess width,
incompatible value types and mixed dual tags fail explicitly, without lazy buffer
allocation. ReverseDiff tracked values are unsupported. Out-of-place calls still
allocate their result array.

Dense array slots retain existing mutable `Array` objects without copying their
contents; their ordinary creating operations can still allocate. Their concrete
element type must match the configured base or invocation dual type (declared
integer element types remain exact). Views and immutable array substitutes fail
explicitly when a dense array slot is required. Other pointer-free isbits values
use `Ref{Union{Nothing,T}}` slots and retain their declared type, which cannot change
under AD. Callable bindings (functions, types and symbolic `FnType` declarations)
never get slots: their declared type does not describe the runtime callable, so
their live intervals stay inside one helper. References to the previous call's
arrays remain until overwritten.
"""
struct SharedChunkFunction{F, S} <: Function
    f::F
    scratch::S
end

"""
    copy(f::SharedChunkFunction)

The evaluator of `f` with fresh scratch of the same sizes and type, so the copy and `f` can be
called independently. The evaluator itself is shared, not copied.
"""
Base.copy(f::SharedChunkFunction) = SharedChunkFunction(f.f, _fresh_chunk_scratch(f.scratch))
_fresh_chunk_scratch(s::NamedTuple) = (; real = zero(s.real), partials = zero(s.partials),
    dual = zero(s.dual), int = zero(s.int), bool = zero(s.bool),
    arrays = Vector{Any}(undef, length(s.arrays)), objects = map(r -> typeof(r)(nothing), s.objects))

# `deepcopy` gives the same independent evaluator as `copy`: fresh scratch, the (stateless)
# evaluator shared. It is recorded in the dict so an evaluator reached twice is copied once.
function Base.deepcopy_internal(f::SharedChunkFunction, dict::IdDict)
    haskey(dict, f) && return dict[f]::SharedChunkFunction
    return dict[f] = copy(f)
end

# The scratch of an evaluator: buffers of the given sizes, and an empty typed reference
# for each slot type of the tuple type `O`. The emitted constructor expression calls this
# with literal arguments, so `eval_or_rgf` builds the scratch by calling it directly.
# The slot types are one `Tuple` type parameter, not a tuple of type values: in a tuple
# value they are only `DataType`s to inference, so each `Ref{Union{Nothing, T}}` would be
# built dynamically, which trimming rejects.
function _make_chunk_scratch(::Type{B}, max_partials::Int, nreal::Int, nint::Int, nbool::Int,
        narrays::Int, ::Type{O}) where {B, O <: Tuple}
    return (; real = zeros(B, nreal), partials = zeros(B, max_partials, nreal),
        dual = zeros(Bool, nreal), int = zeros(Int, nint), bool = zeros(Bool, nbool),
        arrays = Vector{Any}(undef, narrays), objects = _chunk_object_slots(O))
end

@generated function _chunk_object_slots(::Type{O}) where {O <: Tuple}
    slots = Expr(:tuple)
    for T in fieldtypes(O)
        push!(slots.args, :(Ref{Union{Nothing, $T}}(nothing)))
    end
    return slots
end

function _chunk_scratch_from_expr(ex)
    Meta.isexpr(ex, :call) && ex.args[1] === GlobalRef(@__MODULE__, :_make_chunk_scratch) ||
        throw(ArgumentError("unexpected shared chunk scratch expression"))
    return _make_chunk_scratch(ex.args[2:end]...)
end

# A callable binding's declared type describes a call signature, not the runtime
# value: `SymbolicUtils.FnType` is an empty marker struct, so it would pass the
# isbits check, but the bound object is an arbitrary callable (e.g. a cache
# allocator). Such bindings are opaque and never get a typed scratch slot.
function _chunk_callable_type(T)
    T isa Type || return true
    T === Union{} && return false
    return T <: Function || T <: Type || T <: SU.FnType
end

function _chunk_isbits_storage_type(T)
    T isa DataType && isconcretetype(T) && isbitstype(T) || return false
    _chunk_callable_type(T) && return false
    (T <: Ptr || isdefined(Core, :LLVMPtr) && T <: getfield(Core, :LLVMPtr)) && return false
    return all(i -> _chunk_isbits_storage_type(fieldtype(T, i)), 1:fieldcount(T))
end
# A view is a small immutable argument, constructed on the stack for each call.
# D is the concrete dual type of this invocation (or Nothing). Scalar and dual
# values retain their original types; the tag prevents parameter-only arithmetic
# from being silently promoted to dual arithmetic at a helper boundary.
struct SharedChunkScratch{D, S}
    data::S
end

@inline _chunk_dual_type(x) = Nothing
@inline _chunk_dual_type(x::ForwardDiff.Dual) = typeof(x)
@inline _chunk_dual_type(x::AbstractArray{T}) where {T} = T <: ForwardDiff.Dual ? T : Nothing
@inline _chunk_dual_type(x::Tuple) = _chunk_dual_types(x)
@inline function _chunk_dual_type(x::MTKParameters)
    return _chunk_dual_types((x.tunable, x.initials, x.discrete, x.constant))
end
@inline _chunk_dual_types(::Tuple{}) = Nothing
@inline _chunk_dual_types(xs::Tuple) =
    _merge_chunk_duals(_chunk_dual_type(first(xs)), _chunk_dual_types(Base.tail(xs)))
@inline function _merge_chunk_duals(a, b)
    a === Nothing && return b
    b === Nothing && return a
    a === b || throw(ArgumentError("shared chunk scratch does not support mixed dual tags/types"))
    return a
end

@inline function (f::SharedChunkFunction{F, S})(args::Vararg{Any, N}) where {F, S, N}
    D = _chunk_dual_types(args)
    if D !== Nothing
        ForwardDiff.valtype(D) === eltype(f.scratch.real) ||
            throw(ArgumentError("shared chunk scratch does not support nested or mismatched dual value types"))
        ForwardDiff.npartials(D) <= size(f.scratch.partials, 1) ||
            throw(ArgumentError("shared chunk scratch dual width exceeds its preallocated capacity; reserve a larger chunk_eltype"))
    end
    return f.f(SharedChunkScratch{D, S}(f.scratch), args...)
end

# Scratch accessors take a literal slot index. Their result type depends only on
# the scratch type, never on the slot, so constant propagation cannot improve it.
# Without `:none`, every distinct slot adds a const-prop result that each later
# lookup scans linearly: inference of a large chunked function (all helpers in one
# session, as in a trimmed build) becomes quadratic in its number of slot reads.
# They propagate the caller's `@inbounds`: a helper generated with `checkbounds = false`
# reads and writes its slots, whose indices the planner chose within the scratch's sizes,
# without bounds checks.
Base.@constprop :none Base.@propagate_inbounds function _read_chunk(scratch::SharedChunkScratch{D}, slot) where {D}
    data = scratch.data
    value = data.real[slot]
    if D === Nothing || !data.dual[slot]
        return value
    end
    parts = ntuple(i -> data.partials[i, slot], Val(ForwardDiff.npartials(D)))
    return D(value, ForwardDiff.Partials(parts))
end

# A slot's dual flag is read only by an invocation with duals (`D !== Nothing`), and every slot
# it reads was written earlier in the same invocation. An invocation without duals therefore
# leaves the flags as they are.
Base.@constprop :none Base.@propagate_inbounds function _write_chunk!(scratch::SharedChunkScratch{D}, slot, value) where {D}
    data = scratch.data
    if value isa eltype(data.real)
        data.real[slot] = value
        D === Nothing || (data.dual[slot] = false)
    elseif D !== Nothing && value isa D
        data.real[slot] = ForwardDiff.value(value)
        for i in 1:ForwardDiff.npartials(D)
            data.partials[i, slot] = ForwardDiff.partials(value, i)
        end
        data.dual[slot] = true
    elseif value isa Integer || _chunk_widens_to(value, eltype(data.real))
        # A real-typed temporary can hold another real type at run time: the `Int` or `Bool`
        # branch of `ifelse(c, 0, x)`, or a float of lower precision than the base type. Store
        # it as the base type; the next helper reads it as that type. An integer must convert
        # exactly. A `Bool` becomes `0.0`/`1.0` and loses its strong-zero behaviour
        # (`false * NaN === 0.0`, but `0.0 * NaN` is NaN). Any other value (a wider float, a
        # rational, a dual of another type) is a `TypeError` below.
        B = eltype(data.real)
        converted = B(value)
        value isa Integer && converted != value &&
            throw(InexactError(:shared_chunk_scratch, B, value))
        data.real[slot] = converted
        D === Nothing || (data.dual[slot] = false)
    else
        throw(TypeError(:shared_chunk_scratch, "stored scalar type", Union{eltype(data.real), D}, value))
    end
    return nothing
end

# Whether a float converts to the base type `B` without narrowing (e.g. `Float32` into
# `Float64` scratch, but not `Float64` into `Float32` scratch).
@inline _chunk_widens_to(value, ::Type{B}) where {B} =
    value isa Base.IEEEFloat && B <: Base.IEEEFloat && sizeof(value) <= sizeof(B)

# Dense arrays already have heap identity. Retain that existing object, without
# copying its contents or boxing an immutable array/view in type-erased storage.
# Assertions on reads recover the configured concrete element type for inference.
@inline function _chunk_array_type(scratch::SharedChunkScratch, ::Type{T}) where {T <: Array}
    E = eltype(T)
    B = E <: Integer ? E : eltype(scratch.data.real)
    return Array{B, ndims(T)}
end
Base.@constprop :none Base.@propagate_inbounds function _read_chunk_array(scratch::SharedChunkScratch{D}, slot, ::Type{T}) where {D, T <: Array}
    value = scratch.data.arrays[slot]
    if D !== Nothing && !(eltype(T) <: Integer) && value isa Array{D, ndims(T)}
        return value::Array{D, ndims(T)}
    end
    A = _chunk_array_type(scratch, T)
    return value::A
end
# `_chunk_isbits_storage_type` of a value's type, as a constant of the compiled code: the
# recursive check is not folded by inference, and would otherwise run (and dispatch) per call.
@generated _chunk_isbits_value(::V) where {V} = _chunk_isbits_storage_type(V)
Base.@constprop :none Base.@propagate_inbounds function _write_chunk_array!(scratch::SharedChunkScratch{D}, slot, value, ::Type{T}) where {D, T <: Array}
    A = _chunk_array_type(scratch, T)
    # An isbits array value without pointers (e.g. a static array an optimization rule computed
    # in place of the symbolic `Array`) owns no memory another statement could write, so a dense
    # copy of it is the same value. The chunk that computed it keeps the original.
    if value isa AbstractArray{<:Any, ndims(T)} && _chunk_isbits_value(value)
        E = D !== Nothing && !(eltype(T) <: Integer) && eltype(value) === D ? D : eltype(A)
        value = copyto!(Array{E, ndims(T)}(undef, size(value)), value)
    end
    if !(value isa A || D !== Nothing && !(eltype(T) <: Integer) && value isa Array{D, ndims(T)})
        throw(ArgumentError("shared chunk array scratch requires a mutable dense Array with its configured scalar or invocation dual element type"))
    end
    scratch.data.arrays[slot] = value
    return nothing
end

_is_shared_chunk_expr(ex) = Meta.isexpr(ex, :call) && length(ex.args) == 3 &&
    ex.args[1] === GlobalRef(@__MODULE__, :SharedChunkFunction)

function _chunk_flatten!(out, ex)
    if Meta.isexpr(ex, :block)
        foreach(x -> _chunk_flatten!(out, x), ex.args)
    elseif !(ex isa LineNumberNode)
        push!(out, ex)
    end
    return out
end

function _chunk_symbols!(out, ex)
    if ex isa Symbol
        push!(out, ex)
    elseif ex isa Expr && ex.head !== :quote
        foreach(x -> _chunk_symbols!(out, x), ex.args)
    end
    return out
end

function _chunk_replace(ex, replacements)
    ex isa Symbol && return get(replacements, ex, ex)
    ex isa Expr || return ex
    ex.head === :quote && return ex
    return Expr(ex.head, (_chunk_replace(x, replacements) for x in ex.args)...)
end

function _chunk_assignment_counts!(counts, ex)
    ex isa Expr || return counts
    ex.head === :quote && return counts
    if Meta.isexpr(ex, :(=), 2) && ex.args[1] isa Symbol
        lhs = ex.args[1]
        counts[lhs] = get(counts, lhs, 0) + 1
    end
    foreach(x -> _chunk_assignment_counts!(counts, x), ex.args)
    return counts
end

function _chunk_assignment(ex)
    Meta.isexpr(ex, :local, 1) && (ex = ex.args[1])
    return Meta.isexpr(ex, :(=), 2) && ex.args[1] isa Symbol ? ex : nothing
end

_chunk_size_literal(x) = x isa Tuple && all(i -> i isa Int, x) ||
    Meta.isexpr(x, :tuple) && all(i -> i isa Int, x.args)
_chunk_is_fill(f) = f === SU.Code.fill_arr! || f === GlobalRef(SU.Code, :fill_arr!)

# Buffers from SymbolicUtils' allocator protocol, `allocator(reference)(size)`
# (e.g. a cache parameter's `DiffCacheAllocatorAPIWrapper`), and the primitive
# fills that return them. The allocator, not the contents, sets the element type:
# it follows the reference value (scalar or dual), while the symbolic type follows
# the literals written into it, which may be integers.
function _chunk_allocated_buffers(statements)
    curried = Set{Symbol}()
    allocated = Set{Symbol}()
    for stmt in statements
        asg = _chunk_assignment(stmt)
        asg === nothing && continue
        lhs, rhs = asg.args
        Meta.isexpr(rhs, :call) || continue
        f = rhs.args[1]
        if f isa Symbol && length(rhs.args) == 2 && !_chunk_size_literal(rhs.args[2])
            push!(curried, lhs)
        elseif f isa Symbol && f in curried && length(rhs.args) == 2 && _chunk_size_literal(rhs.args[2])
            push!(allocated, lhs)
        elseif _chunk_is_fill(f) && length(rhs.args) >= 2 && rhs.args[2] in allocated
            push!(allocated, lhs)
        end
    end
    return allocated
end

_chunk_is_zero_alloc(f) = f === SU.Code.get_allocator_and_fill_zero! ||
    f === GlobalRef(SU.Code, :get_allocator_and_fill_zero!)

# The statements that take a new buffer from an allocator: `allocator(reference)(size)`
# and its zero-filled form, `get_allocator_and_fill_zero!(allocator(reference), size)`.
function _chunk_allocations(statements)
    curried = Set{Symbol}()
    allocations = Set{Symbol}()
    for stmt in statements
        asg = _chunk_assignment(stmt)
        asg === nothing && continue
        lhs, rhs = asg.args
        Meta.isexpr(rhs, :call) || continue
        f = rhs.args[1]
        if f isa Symbol && length(rhs.args) == 2 && !_chunk_size_literal(rhs.args[2])
            push!(curried, lhs)
        elseif f isa Symbol && f in curried && length(rhs.args) == 2 && _chunk_size_literal(rhs.args[2])
            push!(allocations, lhs)
        elseif _chunk_is_zero_alloc(f) && length(rhs.args) == 3 && rhs.args[2] in curried
            push!(allocations, lhs)
        end
    end
    return allocations
end

# Chunk helpers pass arrays through scratch that holds dense `Array`s only, but MTK's cache
# allocator (`DiffCacheAllocatorAPIWrapper`) returns, for a dual reference, a reinterpreted view
# of its dual storage (its own dense buffer for a scalar one). A chunked function therefore
# takes each allocator buffer as a dense `Array` (`_chunk_dense_buffers`): an `Array` as it is,
# and a view of one as a copy of it. Every later use in the function names that copy, and an
# allocation's contents are undefined until the function writes them (the zero-filled form is
# copied zeroed), so the function computes the same values; the cache's own storage is scratch
# that nothing reads after the call. Storage that is not an `Array` underneath (GPU or static
# arrays) has no dense copy the rest of the function could use, and is an error. Unchunked
# functions, and every other user of the allocator, keep the allocator's buffer as it is.
@inline _chunk_dense_buffer(x::Array) = x
@inline function _chunk_dense_buffer(x::AbstractArray)
    _chunk_array_backed(x) || throw(ArgumentError(LazyString(
        "a chunked function needs allocator buffers stored in a dense Array; got ", typeof(x))))
    return Array(x)
end
_chunk_array_backed(x::Array) = true
_chunk_array_backed(x::Union{Base.ReinterpretArray, Base.ReshapedArray, SubArray}) =
    _chunk_array_backed(parent(x))
_chunk_array_backed(x) = false

function _chunk_dense_buffers(statements, allocations)
    isempty(allocations) && return statements
    return map(statements) do stmt
        asg = _chunk_assignment(stmt)
        asg !== nothing && asg.args[1] in allocations || return stmt
        dense = Expr(:(=), asg.args[1], Expr(:call, _chunk_dense_buffer, asg.args[2]))
        return Meta.isexpr(stmt, :local) ? Expr(:local, dense) : dense
    end
end

# Identify legal cuts using definition/last-use intervals. Unknown types, views,
# non-isbits objects and codegen's miscellaneous locals stay in one helper.
# This also leaves nested conditionals, loops and array kernels entirely intact.
function _shared_chunk_plan(statements, types, target)
    defs = Dict{Symbol, Int}()
    lastuse = Dict{Symbol, Int}()
    repeated = Set{Symbol}()
    opaque = Set{Symbol}()
    reads = Vector{Set{Symbol}}(undef, length(statements))
    for (i, stmt) in enumerate(statements)
        asg = _chunk_assignment(stmt)
        if asg !== nothing
            lhs = asg.args[1]
            haskey(defs, lhs) && push!(repeated, lhs)
            get!(defs, lhs, i)
        end
        # A local introduced inside an indivisible RHS may be visible later in
        # Julia's surrounding scope. Never silently drop that live binding.
        nested_defs = _chunk_assignment_counts!(Dict{Symbol, Int}(), stmt)
        for (sym, count) in nested_defs
            asg !== nothing && sym === asg.args[1] && count == 1 && continue
            haskey(defs, sym) && push!(repeated, sym)
            get!(defs, sym, i)
            push!(opaque, sym)
        end
        reads[i] = _chunk_symbols!(Set{Symbol}(), asg === nothing ? stmt : asg.args[2])
        for sym in reads[i]
            lastuse[sym] = i
        end
    end
    kinds = Dict{Symbol, Symbol}()
    forbidden = zeros(Int, length(statements) + 1)
    for (sym, first) in defs
        last = get(lastuse, sym, first)
        last <= first && continue
        T = get(types, sym, Any)
        kind = sym in repeated || sym in opaque ? :opaque : T === Bool ? :bool :
            T === Int ? :int : T <: Real && !(T <: Integer) ? :real :
            T <: Array && eltype(T) <: Real ? :array :
            _chunk_isbits_storage_type(T) ? :object : :opaque
        kinds[sym] = kind
        if kind === :opaque
            forbidden[first] += 1
            forbidden[last] -= 1
        end
    end
    ranges = UnitRange{Int}[]
    start, active, last_safe = 1, 0, 0
    for i in eachindex(statements)
        active += forbidden[i]
        active == 0 && (last_safe = i)
        if i - start + 1 >= target && last_safe >= start && i < length(statements)
            push!(ranges, start:last_safe)
            start = last_safe + 1
        end
    end
    push!(ranges, start:length(statements))
    owners = zeros(Int, length(statements))
    for (c, range) in enumerate(ranges)
        owners[range] .= c
    end
    slots = Dict{Symbol, Tuple{Symbol, Int}}()
    counts = Dict(:real => 0, :int => 0, :bool => 0, :array => 0, :object => 0)
    for (sym, first) in sort!(collect(defs); by=Base.last)
        last = get(lastuse, sym, first)
        owners[first] == owners[last] && continue
        kind = kinds[sym]
        @assert kind !== :opaque
        slots[sym] = (kind, counts[kind] += 1)
    end
    return (; ranges, slots, counts, reads, defs, lastuse)
end

# Base's built-in scalar n-ary +/* methods are left folds. Under AD, emit
# those exact binary calls in the chunk body, avoiding a boxed union vararg.
# Preserve argument evaluation order; other values keep ordinary dispatch.
@inline _chunk_ad(::SharedChunkScratch{D}) where {D} = D !== Nothing
@inline function _chunk_scalar_arg(::SharedChunkScratch{D}, value) where {D}
    return value isa Union{Float16, Float32, Float64, Bool,
        Int8, Int16, Int32, Int64, Int128, UInt8, UInt16, UInt32, UInt64, UInt128, D}
end

# `SymbolicUtils.Code.fill_arr!(buffer, Val(sz), values...)` and
# `SymbolicUtils.array_literal(sz, values...)` are vararg calls. With scalar/dual
# scratch reads among the values, a call needs union splitting over every argument
# (beyond inference's budget, so a dynamic dispatch that trimming rejects), and a
# vararg helper that loops over its arguments boxes each one it indexes. The
# emitter therefore writes them out: the buffer (or size) and the values are bound
# in argument order, then each value is stored by its own statement, so a store
# splits only that value's small union. The `Val` size of a fill is a literal in
# SymbolicUtils' codegen; the size of an array literal is a value.

# The literal size of a `Val(sz)` argument, or `nothing`.
function _chunk_val_size(x)
    x isa Val && return _chunk_val_size_param(x)
    Meta.isexpr(x, :call, 2) || return nothing
    x.args[1] === Val || x.args[1] === :Val || x.args[1] === GlobalRef(Base, :Val) || return nothing
    sz = x.args[2]
    Meta.isexpr(sz, :tuple) && (sz = Tuple(sz.args))
    return sz isa Tuple && all(i -> i isa Int, sz) ? sz : nothing
end
_chunk_val_size_param(::Val{sz}) where {sz} = sz isa Tuple && all(i -> i isa Int, sz) ? sz : nothing

_chunk_atomic(x) = x isa Union{Symbol, Number, QuoteNode}

# Bind each non-atomic argument to a fresh local, in order; return the operands.
function _chunk_bind_operands!(bindings, args, name)
    return map(args) do arg
        _chunk_atomic(arg) && return arg
        var = gensym(name)
        push!(bindings.args, Expr(:(=), var, arg))
        var
    end
end

# `fill_arr!(buffer, Val(sz), values...)`: store each value at its column-major
# index of `sz` and return the buffer, as the primitive does.
function _chunk_fill_stores(call)
    sz = _chunk_val_size(call.args[3])
    sz === nothing && return call
    values = call.args[4:end]
    prod(sz) == length(values) || throw(ArgumentError(LazyString(
        "fill_arr! of size ", sz, " with ", length(values), " values")))
    bindings = Expr(:block)
    buffer, = _chunk_bind_operands!(bindings, Any[call.args[2]], :buffer)
    values = _chunk_bind_operands!(bindings, values, :v)
    body = Expr(:block)
    for (value, idx) in zip(values, CartesianIndices(sz))
        push!(body.args, Expr(:(=), Expr(:ref, buffer, Tuple(idx)...), value))
    end
    push!(body.args, buffer)
    return Expr(:let, bindings, body)
end

# `array_literal(sz, values...)`: the element type promoted from the runtime values
# as `promote_typeof` does (a right fold, one value at a time, so each step splits
# only a small union), a new array of that type and size, and a store per value in
# column-major order.
function _chunk_literal_stores(call)
    bindings = Expr(:block)
    operands = _chunk_bind_operands!(bindings, call.args[2:end], :v)
    sz, values = operands[1], operands[2:end]
    M = length(values)
    T, vals = gensym(:T), gensym(:vals)
    body = Expr(:block, Expr(:(=), T, Expr(:call, typeof, values[M])))
    for i in (M - 1):-1:1
        push!(body.args, Expr(:(=), T, Expr(:call, promote_type, Expr(:call, typeof, values[i]), T)))
    end
    push!(body.args, Expr(:(=), vals, Expr(:call, _chunk_literal_array, sz, T, M)))
    stores = Expr(:block)
    for (i, value) in enumerate(values)
        push!(stores.args, Expr(:(=), Expr(:ref, vals, i), value))
    end
    push!(body.args, Expr(:macrocall, GlobalRef(Base, Symbol("@inbounds")), LineNumberNode(0), stores))
    push!(body.args, vals)
    return Expr(:let, bindings, body)
end

@inline function _chunk_literal_array(sz::NTuple{N, Int}, ::Type{E}, M::Int) where {N, E}
    prod(sz) == M || throw(DimensionMismatch(LazyString("new dimensions ", sz,
        " must be consistent with array size ", M)))
    return Array{E}(undef, sz...)
end

# A by-value array constructor (e.g. `SVector{3}(a, b, c)`) on values that under AD may each
# be the invocation's dual or not. A call needs union splitting over every argument, beyond
# inference's budget for three or more (a dynamic dispatch, which trimming rejects), and its
# result would be a union that every later operation splits again. Under AD each real argument
# is converted to the invocation's dual type, so the call and its result are concrete; the
# values are unchanged (a converted value has zero partials). Which arguments are real is
# decided by their codegen symtype (`types`), not by their runtime type: an argument whose
# symtype is an `Integer` (`Bool` included), or an integer literal, is never a dual and stays as
# it is, so a constructor of `Int`s or `Bool`s (`SVector{2, Bool}`, an index pair) takes no dual.
# Every other argument is converted, also when it holds an `Int` at run time (a real `ifelse`
# with an integer branch), so it is the dual type on every path rather than `Union{Int, Dual}`.
# Without AD the arguments are as they are. The arguments are bound in order first.
function _chunk_constructor_call(call, scratch, types)
    # A constructor with a concrete, non-dual element type (`SVector{3, Float64}(a, b, c)`, e.g.
    # built from parameter-only operands) converts its operands itself; lifting them to the
    # invocation's dual type would make the call fail under AD.
    E = eltype(call.args[1])
    isconcretetype(E) && !(E <: ForwardDiff.Dual) && return call
    bindings = Expr(:block)
    originals = call.args[2:end]
    args = _chunk_bind_operands!(bindings, originals, :c)
    converted = map(originals, args) do original, arg
        _chunk_integer_operand(original, types) ? arg : Expr(:call, _chunk_ad_real, scratch, arg)
    end
    return Expr(:let, bindings, Expr(:call, call.args[1], converted...))
end
# Whether a constructor operand is an integer by its codegen symtype: an integer literal, or a
# local or argument whose symtype is an `Integer`.
# This assumes every operand is a symbol or a literal, as in the code `fast_toexpr` emits from the
# IR, where `codegen!` binds each node to a local whose symtype the LHS hook records. A compound
# operand (an `Expr`, such as `n + 1`) has no symtype here and is converted like a real one; an
# integer-only constructor given one would get a dual under AD. The tests pin this.
function _chunk_integer_operand(x, types)
    x isa Integer && return true
    x isa Symbol || return false
    T = get(types, x, Any)
    return T isa Type && T !== Union{} && T <: Integer
end
@inline function _chunk_ad_real(::SharedChunkScratch{D}, x) where {D}
    D === Nothing && return x
    return x isa Real ? convert(D, x) : x
end

# `types` are the codegen symtypes of the locals and arguments (none known by default).
function _chunk_nary_call(rhs, scratch, protected, types = Dict{Symbol, Any}())
    rhs isa Expr || return rhs
    rhs.head in (:quote, :function, :->) && return rhs
    copy = Expr(rhs.head, (_chunk_nary_call(a, scratch, protected, types) for a in rhs.args)...)
    if Meta.isexpr(copy, :call) && length(copy.args) > 2 && _chunk_value_array_type(copy.args[1])
        return _chunk_constructor_call(copy, scratch, types)
    end
    Meta.isexpr(copy, :call) && length(copy.args) > 3 || return copy
    op = copy.args[1]
    if op === SU.Code.fill_arr! || op === GlobalRef(SU.Code, :fill_arr!)
        return _chunk_fill_stores(copy)
    end
    if op === SU.array_literal || op === GlobalRef(SU, :array_literal)
        return _chunk_literal_stores(copy)
    end
    name = op === (+) || op === :+ ? :+ : op === (*) || op === :* ? :* :
        op isa GlobalRef && op.mod === Base && op.name in (:+, :*) ? op.name :
        Meta.isexpr(op, :.) && op.args[1] in (Base, :Base) &&
            op.args[end] in (QuoteNode(:+), QuoteNode(:*)) ? op.args[end].value : nothing
    name === nothing && return copy
    base_op = name === :+ ? (+) : (*)
    op_var = gensym(:f)
    bindings = Expr(:block, Expr(:(=), op_var, op))
    args = copy.args[2:end]
    originals = args
    atomic = all(a -> a isa Union{Symbol, Number, QuoteNode}, args)
    if !atomic
        args = map(args) do arg
            var = gensym(:a)
            push!(bindings.args, Expr(:(=), var, arg))
            var
        end
    end
    folded = args[1]
    for arg in args[2:end]
        folded = Expr(:call, base_op, folded, arg)
    end
    condition = :($(_chunk_ad)($scratch) && $op_var === $base_op)
    for (original, arg) in zip(originals, args)
        original isa Symbol && haskey(protected, original) && protected[original][1] in (:real,:int,:bool) && continue
        original isa Union{Float16, Float32, Float64, Bool, Int, UInt} && continue
        condition = Expr(:&&, condition, Expr(:call, _chunk_scalar_arg, scratch, arg))
    end
    return Expr(:let, bindings, Expr(:if, condition, folded, Expr(:call, op_var, args...)))
end

# Only the constructor rewrite, for a statement that is not an assignment to a local.
function _chunk_constructor_calls(ex, scratch, types)
    ex isa Expr || return ex
    ex.head in (:quote, :function, :->) && return ex
    copy = Expr(ex.head, (_chunk_constructor_calls(a, scratch, types) for a in ex.args)...)
    if Meta.isexpr(copy, :call) && length(copy.args) > 2 && _chunk_value_array_type(copy.args[1])
        return _chunk_constructor_call(copy, scratch, types)
    end
    return copy
end

function _chunk_nary_statement(stmt, scratch, protected, types = Dict{Symbol, Any}())
    asg = _chunk_assignment(stmt)
    asg === nothing && return _chunk_constructor_calls(stmt, scratch, types)
    assignment = Expr(:(=), asg.args[1], _chunk_nary_call(asg.args[2], scratch, protected, types))
    return Meta.isexpr(stmt, :local) ? Expr(:local, assignment) : assignment
end

# Returns/gotos belong to their original function scope; quoting can hide active
# interpolation. These are not straight-line chunk boundaries. Nested function
# bodies retain their own return scopes and are never partitioned here.
function _chunk_scope_supported(ex, nested=false)
    ex isa Expr || return true
    ex.head in (:quote, :$, :global, :symbolicgoto, :symboliclabel) && return false
    ex.head === :return && !nested && return false
    child_nested = nested || ex.head in (:function, :->)
    return all(x -> _chunk_scope_supported(x, child_nested), ex.args)
end

# The planner tracks a local by its plain `name = value` (or `local name = value`)
# definition. Other forms that bind names in the function's scope (destructuring
# `(a, b) = t`, typed `a::T = x`, `local a, b`, updates `a += x`, named `function f(...)` or
# `f(x) = ...`, `const`/`global`) are not recognized as definitions, so such a name could be used past a cut
# without a scratch slot. A function containing them is not partitioned. Bindings scoped to a
# loop, `let`, comprehension or anonymous function do not leak and are allowed.
function _chunk_definitions_supported(ex)
    ex isa Expr || return true
    head = ex.head
    head === :quote && return true
    if head === :(=)
        lhs = ex.args[1]
        lhs isa Symbol || Meta.isexpr(lhs, (:ref, :.)) || return false
        return all(_chunk_definitions_supported, ex.args[2:end])
    elseif head === :local
        length(ex.args) == 1 &&
            (ex.args[1] isa Symbol || Meta.isexpr(ex.args[1], :(=))) || return false
    elseif head === :function
        # Only an anonymous `function (args...)`; its body is a scope of its own.
        return Meta.isexpr(ex.args[1], :tuple)
    elseif head === :->
        return true
    elseif head in (:for, :let, :generator, :comprehension, :while)
        # The iteration or `let` bindings are scoped to the construct; check its body.
        body = head === :generator ? ex.args[1] : head === :comprehension ? ex.args[1] : ex.args[end]
        return _chunk_definitions_supported(body)
    elseif head in (:const, :global, :struct, :abstract, :primitive, :module, :macro)
        return false
    elseif _chunk_is_update_head(head)
        # `a += x` rebinds `a` without a plain definition. An update of an element or a
        # field (`out[i] += x`) only mutates, like `out[i] = x`.
        ex.args[1] isa Symbol && return false
    end
    return all(_chunk_definitions_supported, ex.args)
end

# An updating assignment (`+=`, `-=`, `*=`, `^=`, `|=`, ...; not the dotted forms, which
# mutate their left-hand side in place and bind nothing).
function _chunk_is_update_head(head)
    head isa Symbol || return false
    s = String(head)
    return ncodeunits(s) >= 2 && endswith(s, "=") && !startswith(s, ".") &&
        !(head in (:(=), :(==), :(===), :(!=), :(<=), :(>=), :(=>)))
end

function _shared_chunk_expr(fn, types, target, real_type, suppress_bounds::Bool=false, strict::Bool=false)
    Meta.isexpr(fn, :function, 2) || throw(ArgumentError("unsupported chunk signature"))
    if !_chunk_scope_supported(fn.args[2])
        strict && throw(ArgumentError("require_chunking: unsupported scope control or quote"))
        return fn
    end
    if !_chunk_definitions_supported(fn.args[2])
        strict && throw(ArgumentError(
            "require_chunking: unsupported definition form (destructuring, typed, updating, multi-name `local` or named function)"))
        return fn
    end
    all(x -> x isa Symbol, fn.args[1].args) ||
        throw(ArgumentError("unsupported chunk arguments"))
    statements = _chunk_flatten!(Any[], fn.args[2])
    raw_start = findfirst(statements) do stmt
        asg = _chunk_assignment(stmt)
        asg !== nothing && startswith(string(asg.args[1]), "##cse#")
    end
    # The public primitive emitter starts its computation with CSE declarations.
    # Wrapper bindings are evaluated once, in their original position, and passed
    # to helpers. Their private RHS locals can reuse names independently.
    raw_start = something(raw_start, 1)
    prefix = statements[1:(raw_start - 1)]
    statements = statements[raw_start:end]
    # A simple SSA alias has no computation or snapshot of memory. Eliminate it
    # rather than keeping an array argument live across every chunk.
    counts = _chunk_assignment_counts!(Dict{Symbol, Int}(), fn.args[2])
    types = copy(types)
    for (sym, n) in counts
        n > 1 && (types[sym] = Any)
    end
    aliases = Dict{Symbol, Any}()
    defined = Set{Symbol}()
    for stmt in prefix
        asg = _chunk_assignment(stmt)
        asg === nothing || push!(defined, asg.args[1])
    end
    filtered = Any[]
    for (index, stmt) in enumerate(statements)
        stmt = _chunk_replace(stmt, aliases)
        asg = _chunk_assignment(stmt)
        rhs = asg === nothing ? nothing : asg.args[2]
        stable_alias = rhs isa Symbol &&
            (rhs in fn.args[1].args || rhs in defined) &&
            (get(counts, rhs, 0) == 0 || get(counts, rhs, 0) == 1 && rhs in defined)
        # A singleton function object (e.g. `-` passed to a higher-order call)
        # has neither state nor identity: substitute it like a literal rather
        # than keeping an opaque callable binding live across chunks.
        singleton_function = rhs isa Function && Base.issingletontype(typeof(rhs))
        if asg !== nothing && get(counts, asg.args[1], 0) == 1 &&
                (stable_alias || singleton_function || rhs isa Type || rhs isa Number)
            if stable_alias && get(types, rhs, Any) === Any && get(counts, rhs, 0) <= 1
                types[rhs] = get(types, asg.args[1], Any)
            end
            aliases[asg.args[1]] = asg.args[2]
            index == length(statements) && push!(filtered, asg.args[2])
        else
            push!(filtered, stmt)
        end
        asg === nothing || push!(defined, asg.args[1])
    end
    # The primitive small-array fill returns its first argument. Its private
    # declaration has no IR type entry; preserve the destination's known type
    # without removing, repeating or moving the mutating call.
    for stmt in filtered
        asg = _chunk_assignment(stmt)
        asg === nothing && continue
        lhs, rhs = asg.args
        if get(counts, lhs, 0) == 1 && get(types, lhs, Any) === Any &&
                Meta.isexpr(rhs, :call) && length(rhs.args) >= 3 &&
                (rhs.args[1] === SU.Code.fill_arr! ||
                 rhs.args[1] === GlobalRef(SU.Code, :fill_arr!)) &&
                rhs.args[2] isa Symbol && get(types, rhs.args[2], Any) <: Array
            types[lhs] = types[rhs.args[2]]
        end
    end
    # An allocator buffer declared with integer contents holds the allocator's
    # scalar or dual elements; store it under that real-array contract.
    for sym in _chunk_allocated_buffers(filtered)
        T = get(types, sym, Any)
        if T isa DataType && T <: Array && eltype(T) <: Integer
            types[sym] = Array{Real, ndims(T)}
        end
    end
    # Private allocator locals gain their symbolic array type through the alias
    # above, sometimes only after their eltype declaration. Do this in a second
    # pass. Array eltype cannot change when its contents are filled or mutated.
    rematerialize = Dict{Symbol, Any}()
    for stmt in filtered
        asg = _chunk_assignment(stmt)
        asg === nothing && continue
        lhs, rhs = asg.args
        if get(counts, lhs, 0) == 1 && Meta.isexpr(rhs, :call, 2) &&
                (rhs.args[1] === eltype || rhs.args[1] === GlobalRef(Base, :eltype)) &&
                rhs.args[2] isa Symbol && get(counts, rhs.args[2], 0) <= 1 &&
                get(types, rhs.args[2], Any) <: Array
            rematerialize[lhs] = rhs
        elseif get(counts, lhs, 0) == 1 && _chunk_immutable_constructor_call(rhs, counts, types)
            rematerialize[lhs] = _chunk_replace(rhs, rematerialize)
        end
    end
    remaining = Any[]
    for (index, stmt) in enumerate(filtered)
        asg = _chunk_assignment(stmt)
        if asg !== nothing && haskey(rematerialize, asg.args[1])
            # As for aliases: a removed final statement is still the return value.
            index == length(filtered) &&
                push!(remaining, _chunk_replace(rematerialize[asg.args[1]], rematerialize))
        else
            push!(remaining, _chunk_replace(stmt, rematerialize))
        end
    end
    filtered = remaining
    # A pre-existing literal object is a reference, not a computation. Bind
    # it once with the wrapper bindings instead of making its uses an opaque
    # live interval. Keep expressions/global lookups in their original order.
    literal_bindings = Any[]
    stream = Any[]
    for (index, stmt) in enumerate(filtered)
        asg = _chunk_assignment(stmt)
        rhs = asg === nothing ? nothing : asg.args[2]
        literal_reference = !(rhs isa Union{Expr, Symbol, GlobalRef, QuoteNode, LineNumberNode}) &&
            !isbitstype(typeof(rhs))
        if asg !== nothing && get(counts, asg.args[1], 0) == 1 && literal_reference
            push!(literal_bindings, stmt)
            index == length(filtered) && push!(stream, asg.args[1])
        else
            push!(stream, stmt)
        end
    end
    filtered = stream
    first_cse = findfirst(filtered) do stmt
        asg = _chunk_assignment(stmt)
        asg !== nothing && startswith(string(asg.args[1]), "##cse#")
    end
    first_cse = something(first_cse, 1)
    prologue = [prefix; literal_bindings; filtered[1:(first_cse - 1)]]
    filtered = filtered[first_cse:end]
    prologue_args = Symbol[]
    for stmt in prologue
        asg = _chunk_assignment(stmt)
        asg === nothing || push!(prologue_args, asg.args[1])
    end
    unique!(prologue_args)
    plan = _shared_chunk_plan(filtered, types, target)
    strict && any(r -> length(r) > target, plan.ranges) && throw(ArgumentError(
        "require_chunking: an opaque live interval exceeds chunk_size; no bounded partition is supported"))
    # One range within the bound: the statements fit one chunk, so the function stays whole,
    # strictly chunked or not. (The size estimate that selects chunking counts the IR before the
    # optimization rules, aliases and literal bindings are taken out, so this happens.)
    length(plan.ranges) > 1 || return fn
    # Only the helpers' statements: the wrapper's bindings reach the helpers as they are.
    filtered = _chunk_dense_buffers(filtered, _chunk_allocations([prologue; filtered]))
    used_bindings = Set{Symbol}()
    foreach(reads -> union!(used_bindings, reads), plan.reads)
    filter!(arg -> arg in used_bindings, prologue_args)
    scratch = gensym(:s)
    signature = Expr(:tuple, scratch, fn.args[1].args...)
    wrapper = if suppress_bounds && !isempty(prologue)
        Expr(:block, Expr(:macrocall, GlobalRef(Base, Symbol("@inbounds")),
            LineNumberNode(0), Expr(:block, prologue...)))
    else
        Expr(:block, prologue...)
    end
    # Pack wrapper bindings once. Repeating every live binding as a positional
    # call argument makes the parent's lowering grow with chunks times bindings.
    bindings = gensym(:bindings)
    isempty(prologue_args) || push!(wrapper.args,
        Expr(:(=), bindings, Expr(:tuple, prologue_args...)))
    for range in plan.ranges
        body = Expr(:block)
        needed = Set{Symbol}()
        for i in range
            union!(needed, plan.reads[i])
        end
        helper_signature = Expr(:tuple, signature.args...)
        if !isempty(prologue_args)
            push!(helper_signature.args, bindings)
            for (index, arg) in enumerate(prologue_args)
                arg in needed || continue
                push!(body.args, Expr(:local, Expr(:(=), arg, Expr(:ref, bindings, index))))
            end
        end
        for sym in sort!(collect(needed); by=string)
            haskey(plan.slots, sym) || continue
            plan.defs[sym] < first(range) || continue
            kind, slot = plan.slots[sym]
            load = kind === :real ? :($(_read_chunk)($scratch, $slot)) :
                kind === :array ? :($(_read_chunk_array)($scratch, $slot, $(types[sym]))) :
                kind === :object ? :($scratch.data.objects[$slot][]::$(types[sym])) :
                :($scratch.data.$kind[$slot])
            assignment = Expr(:(=), sym, load)
            push!(body.args, sym in helper_signature.args ? assignment : Expr(:local, assignment))
        end
        for i in range
            stmt = _chunk_nary_statement(filtered[i], scratch, plan.slots, types)
            push!(body.args, stmt)
            asg = _chunk_assignment(stmt)
            if asg !== nothing && haskey(plan.slots, asg.args[1])
                sym = asg.args[1]
                kind, slot = plan.slots[sym]
                if kind === :real
                    push!(body.args, :($(_write_chunk!)($scratch, $slot, $sym)))
                elseif kind === :array
                    push!(body.args, :($(_write_chunk_array!)($scratch, $slot, $sym, $(types[sym]))))
                elseif kind === :object
                    push!(body.args, :($scratch.data.objects[$slot][] = $sym::$(types[sym])))
                else
                    T = kind === :int ? Int : Bool
                    push!(body.args, :($scratch.data.$kind[$slot] = $sym::$T))
                end
            end
        end
        # Only the final helper returns the original return expression.
        range === plan.ranges[end] || push!(body.args, nothing)
        # The `noinline` annotation must be a top-level statement of the helper's body, so it
        # stays outside `@inbounds`.
        helper_body = Expr(:block, Expr(:meta, :noinline), suppress_bounds ? Expr(:macrocall,
            GlobalRef(Base, Symbol("@inbounds")), LineNumberNode(0), body) : body)
        helper = Expr(:function, helper_signature, helper_body)
        push!(wrapper.args, Expr(:call, helper, helper_signature.args...))
    end
    evaluator = Expr(:function, signature, wrapper)
    base_type = real_type <: ForwardDiff.Dual ? ForwardDiff.valtype(real_type) : real_type
    max_partials = real_type <: ForwardDiff.Dual ? ForwardDiff.npartials(real_type) : 15
    object_types = Vector{Any}(undef, plan.counts[:object])
    for (sym, (kind, slot)) in plan.slots
        kind === :object && (object_types[slot] = types[sym])
    end
    # Literal arguments only (types and integers), so `eval_or_rgf` can build the scratch
    # without evaluating code, and every evaluation of the expression gets its own scratch.
    buffers = Expr(:call, GlobalRef(@__MODULE__, :_make_chunk_scratch), base_type, max_partials,
        plan.counts[:real], plan.counts[:int], plan.counts[:bool], plan.counts[:array],
        Tuple{object_types...})
    return Expr(:call, GlobalRef(@__MODULE__, :SharedChunkFunction), evaluator, buffers)
end

# Use the same Func / MakeArray / SetArray primitives and rewrite options as
# Symbolics.codegen_function. Its documented CodegenState declaration hook supplies
# symbolic types; no names, dependency trees or operations are reconstructed.
# The Julia type a binding's value has at run time, as far as codegen knows it. A node's
# symtype names the array type of the symbolic value, but an optimization rule may build that
# value with another container's constructor, e.g. `SVector{3}(a, b, c)` for `[a, b, c]`. The
# constructor is then the better bound: a dense `Array` slot cannot hold it. A non-concrete
# bound gives an opaque binding, which the planner keeps within one chunk.
function _chunk_binding_type(node)
    T = SU.symtype(node)
    SU.iscall(node) || return T
    op = SU.operation(node)
    return T <: AbstractArray && op isa Type && op <: AbstractArray && !(op <: Array) ? op : T
end

# A call of a non-`Array` array value type's constructor (e.g. `SVector{3}(a, b, c)`) on
# scalar literals and single-assignment scalar bindings. Such a value has no dense Array slot,
# but constructing it again is cheap and yields an equal value, so its uses construct it in
# place and only the operands cross chunk boundaries. The type must hold its elements by value
# (numbers or tuples): a wrapper of array storage (e.g. `SizedVector`, `Diagonal`) would give
# each use its own storage, so a write through one use would be lost to the others.
function _chunk_immutable_constructor_call(rhs, counts, types)
    Meta.isexpr(rhs, :call) && _chunk_value_array_type(rhs.args[1]) || return false
    return all(rhs.args[2:end]) do arg
        arg isa Symbol ? get(counts, arg, 0) <= 1 && get(types, arg, Any) <: Number :
            arg isa Number
    end
end
# A non-`Array` array type that holds its elements by value (e.g. a static array).
function _chunk_value_array_type(op)
    op isa Type && op <: AbstractArray && !(op <: Array) || return false
    T = Base.unwrap_unionall(op)
    T isa DataType && !isabstracttype(T) && !ismutabletype(T) || return false
    return all(_chunk_value_field_type, fieldtypes(T))
end
_chunk_value_field_type(F::TypeVar) = _chunk_value_field_type(F.ub)
_chunk_value_field_type(F) = F isa Type && (F <: Number || F <: Tuple)

function _shared_chunk_codegen(ir, expr, args, opts, target, real_type, strict::Bool=false)
    Code = SU.Code
    args = Symbolics.canonicalize_args(args, !opts.checkbounds)
    ir, expr = Code.apply_optimization_rules(ir, expr, opts.optimize)
    _check_chunk_options(1, real_type, false)
    result = Expr[]
    for iip in (false, true)
        if !iip && opts.similarto === nothing
            whole_opts = setproperties(opts, (; iip_config=(true, false), optimize=nothing))
            push!(result, Symbolics.codegen_function(ir, expr, args, whole_opts)[1])
            continue
        end
        types = Dict{Symbol, Any}()
        hook = function (cs, idx, lhs)
            idx == -1 || (types[lhs] = _chunk_binding_type(cs.ir[idx]))
            return lhs
        end
        rewrites = Dict{Any, Any}(
            :nanmath => opts.nanmath, :sort_addmul => opts.sort_addmul,
            :scalarize_single_element_regions => opts.scalarize_single_element_regions,
            Code.FUSE_BROADCASTS_KEY => opts.fuse_broadcasts,
            Code.FUSE_UNALIAS_KEY => opts.fuse_unalias,
            Code.FUSE_OUTPUT_ELTYPE_KEY => opts.fuse_output_eltype,
            Code.USE_LITERAL_POW_KEY => opts.use_literal_pow,
            Code.LHS_HOOK_KEY => hook)
        primitive = if iip
            opts.wrap_code[2](Func([Symbolics.IIP_OUTSYM; args], [],
                Symbolics.set_array(nothing, args, Symbolics.IIP_OUTSYM,
                    opts.outputidxs, expr, opts.checkbounds, opts.skipzeros)))
        else
            opts.wrap_code[1](Func(args, [], Symbolics.make_array(nothing, args, expr, opts.similarto)))
        end
        fn = Code.fast_toexpr(primitive, ir, rewrites)
        fn = _shared_chunk_expr(fn, types, target, real_type, !opts.checkbounds, strict)
        # Chunk methods and their wrapper prologue already carry the caller's
        # bounds option. A whole fallback still needs the ordinary wrapper.
        if !opts.checkbounds && !_is_shared_chunk_expr(fn)
            fn.args[2] = Expr(:macrocall, GlobalRef(Base, Symbol("@inbounds")), LineNumberNode(0), fn.args[2])
        end
        push!(result, fn)
    end
    return (result[1], result[2])
end
