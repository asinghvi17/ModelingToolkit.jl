using ModelingToolkitBase, ForwardDiff, Serialization, Test
using ModelingToolkitBase: t_nounits as t, D_nounits as D
using StaticArrays: SVector
import ModelingToolkitBase as MTKB

# A module of its own, to evaluate generated chunk expressions outside ModelingToolkitBase.
module ChunkEvalTarget
import ModelingToolkitBase
ModelingToolkitBase.RuntimeGeneratedFunctions.init(@__MODULE__)
end

function warmed_allocations(f::F, out, args...) where {F}
    f(out, args...)
    @allocated f(out, args...)
end

@testset "one shared CPU DAG and owned typed scratch" begin
    @variables x(t)[1:32]
    sys = mtkcompile(System([D(x[i]) ~ x[i] for i in 1:32], t; name=:shared_scratch))
    acc = sum(x)
    for i in 1:400
        acc = sin(acc + x[mod1(i, 32)])
    end
    values = MTKB.SU.unwrap.([acc + x[i] for i in 1:32])
    args = Any[MTKB.flat_unknowns(sys), MTKB.reorder_parameters(sys)..., t]
    baseline = MTKB.build_function_wrapper(sys, values, args...; output_type=Array)
    p = MTKB.MTKParameters(sys, [])
    u = collect(range(-0.3,0.5;length=32))
    states = (u, Float32.(u), [ForwardDiff.Dual(v,(1.0,-0.5)) for v in u])
    for state in states
        pair = MTKB.build_function_wrapper(sys, values, args...;
            chunk_size=200, chunk_eltype=eltype(state), require_chunking=true, output_type=Array)
        @test all(MTKB._is_shared_chunk_expr, pair)
        if eltype(state) === Float64
            candidate=MTKB.eval_or_rgf(pair[1]); reference=MTKB.eval_or_rgf(baseline[1])
            @test isequal(ForwardDiff.jacobian(x->candidate(x,p,0.0),state),
                ForwardDiff.jacobian(x->reference(x,p,0.0),state))
        end
        @test ncodeunits(string(pair)) <= 1.3 * ncodeunits(string(baseline))
        for i in 1:2
            f = MTKB.eval_or_rgf(pair[i])
            reference = MTKB.eval_or_rgf(baseline[i])
            io = IOBuffer(); serialize(io,f); seekstart(io); restored=deserialize(io)
            @test restored.scratch.real !== f.scratch.real
            @test deepcopy(f).scratch.real !== f.scratch.real
            @test eltype(f.scratch.real) === (eltype(state) <: ForwardDiff.Dual ? Float64 : eltype(state))
            fill!(restored.scratch.real, eltype(restored.scratch.real)(NaN))
            if i == 1
                @test isequal(Base.invokelatest(restored,state,p,0.0),
                    Base.invokelatest(reference,state,p,0.0))
            else
                a,b = similar(state),similar(state)
                Base.invokelatest(reference,a,state,p,0.0)
                @test Base.invokelatest(restored,b,state,p,0.0) === b
                @test isequal(a,b)
                @test Base.invokelatest(warmed_allocations,restored,b,state,p,0.0) == 0
            end
        end
    end
    @test_throws ArgumentError MTKB.build_function_wrapper(sys,values,args...;
        chunk_size=200, chunk_eltype=Real, require_chunking=true, output_type=Array)
    pair=MTKB.build_function_wrapper(sys,values,args...;
        chunk_size=200, require_chunking=true, output_type=Array)
    actual=similar(states[3]); expected=similar(states[3])
    Base.invokelatest(MTKB.eval_or_rgf(pair[2]),actual,states[3],p,0.0)
    Base.invokelatest(MTKB.eval_or_rgf(baseline[2]),expected,states[3],p,0.0)
    @test isequal(actual,expected)
end

@testset "cross-boundary slot types and opaque lifetime" begin
    statements=Any[:(a=sin(x)),:(b=a+x),:(i=x>0 ? 9007199254740993 : 0),
        :(flag=x>0),:(c=b*a),:(d=c+b),:(out[1]=flag ? d : a),:(out[2]=i),:out]
    types=Dict{Symbol,Any}(:a=>Real,:b=>Real,:c=>Real,:d=>Real,:i=>Int,:flag=>Bool)
    plan=MTKB._shared_chunk_plan(statements,types,2)
    @test plan.counts[:int] == plan.counts[:bool] == 1
    @test length(unique(values(plan.slots))) == length(plan.slots)
    fn=Expr(:function,Expr(:tuple,:out,:x),Expr(:block,statements...))
    f=MTKB.eval_or_rgf(MTKB._shared_chunk_expr(fn,types,2,Float64))
    out=zeros(Int,2)
    Base.invokelatest(f,out,0.0)
    @test out[2] == 0
    # Integer values above 2^53 never pass through floating-point slots.
    integer_out=Vector{Any}(undef,2)
    Base.invokelatest(f,integer_out,1.0)
    @test integer_out[2] === 9007199254740993
    hidden=Any[:(a=begin hidden=sin(x); hidden+x end),:(b=a*x),:(out[1]=hidden+b),:out]
    @test first(MTKB._shared_chunk_plan(hidden,Dict(:a=>Real,:b=>Real),1).ranges) == 1:3
end

@testset "mixed scalar/dual slots, n-ary arithmetic and bounded default AD" begin
    # Parameter-only intermediates remain Float64 when the state is Dual.
    fn = :(function (out,x,p)
        a = sin(p)
        b = cos(p)
        c = sin(x)
        d = cos(x)
        e = (a+b+c+d+a+b+c+d) + a
        f = sin(e)
        h = a*b*c*d*a*b*c*d
        g = f+a+b+c+d+a+b+c+d+h
        out[1] = g
        out
    end)
    types=Dict{Symbol,Any}(s=>Real for s in (:a,:b,:c,:d,:e,:f,:g,:h))
    chunked=MTKB._shared_chunk_expr(fn,types,2,Float64)
    reference=MTKB.eval_or_rgf(fn)
    f=MTKB.eval_or_rgf(chunked)
    for x in (0.3,ForwardDiff.Dual(0.3,ntuple(i->Float64(i),12)))
        out,expected=similar([x]),similar([x])
        Base.invokelatest(reference,expected,x,0.7)
        Base.invokelatest(f,out,x,0.7)
        @test isequal(out,expected)
        @test Base.invokelatest(warmed_allocations,f,out,x,0.7) == 0
    end
    conditional=:(function (out,x)
        a = x > 0 ? x : 1.0
        b = sin(a)
        c = b+a
        out[1] = c
        out
    end)
    f=MTKB.eval_or_rgf(MTKB._shared_chunk_expr(conditional,Dict(:a=>Real,:b=>Real,:c=>Real),1,Float64))
    reference=MTKB.eval_or_rgf(conditional)
    for value in (-0.3,0.3,-0.3)
        x=ForwardDiff.Dual(value,(1.0,2.0))
        out,expected=similar([x]),similar([x])
        Base.invokelatest(reference,expected,x)
        Base.invokelatest(f,out,x)
        @test isequal(out,expected)
        @test Base.invokelatest(warmed_allocations,f,out,x) == 0
    end
end

@testset "n-ary array fallback and argument effect order" begin
    arrays=:(function (out,x)
        a = [x]
        b = [x]
        c = [x]
        d = a+b+c
        out[1] = d[1]
        e = sin(x)
        out[2] = e
        out
    end)
    candidate=MTKB.eval_or_rgf(MTKB._shared_chunk_expr(arrays,Dict(:e=>Real),2,Float64))
    reference=MTKB.eval_or_rgf(arrays)
    x=ForwardDiff.Dual(0.3,(1.0,2.0))
    out,expected=similar([x,x]),similar([x,x])
    Base.invokelatest(candidate,out,x)
    Base.invokelatest(reference,expected,x)
    @test isequal(out,expected)
    calls=Int[]
    sandbox=Module(gensym(:ArgumentOrder))
    Core.eval(sandbox,:(const calls=$calls))
    fn=:(function (out,x,p)
        a=sin(x)
        b=+(begin push!(calls,1); a end, begin push!(calls,2); p end,
            begin push!(calls,3); a end, begin push!(calls,4); p end)
        c=b+a
        out[1]=c
        out
    end)
    candidate=Core.eval(sandbox,MTKB._shared_chunk_expr(fn,Dict(:a=>Real,:b=>Real,:c=>Real),1,Float64))
    reference=Core.eval(sandbox,fn)
    Base.invokelatest(reference,expected,x,0.7)
    @test calls == [1,2,3,4]
    empty!(calls)
    Base.invokelatest(candidate,out,x,0.7)
    @test calls == [1,2,3,4]
    @test isequal(out[1],expected[1])
end

@testset "scope exits and quoted code stay unsplit" begin
    returning=:(function (out,x)
        a=sin(x)
        x>0 && return out
        b=cos(a)
        out[1]=b
        out
    end)
    @test MTKB._shared_chunk_expr(returning,Dict(:a=>Real,:b=>Real),1,Float64) == returning
    quoted=:(function (out,x)
        a=sin(x)
        b=quote a+x end
        out[1]=a
        out
    end)
    @test MTKB._shared_chunk_expr(quoted,Dict(:a=>Real),1,Float64) == quoted
end

function warmed_array_allocations(f::F,out,args...) where {F}
    f(out,args...)
    @allocated f(out,args...)
end
@testset "dense array references cross chunks without scratch allocation" begin
    fn=:(function (out,x,v)
        a=identity(v)
        b=sin(x)
        c=a[1]+b
        d=c+x
        out[1]=d+a[end]
        out
    end)
    types=Dict{Symbol,Any}(:a=>Vector{Real},:b=>Real,:c=>Real,:d=>Real)
    ex=MTKB._shared_chunk_expr(fn,types,2,Float64,false,true)
    @test MTKB._is_shared_chunk_expr(ex)
    reference=MTKB.eval_or_rgf(fn)
    candidate=MTKB.eval_or_rgf(ex)
    @test length(candidate.scratch.arrays)==1
    for x in (0.3,ForwardDiff.Dual(0.3,(1.0,-0.5)))
        for v in ([0.2,0.7], [ForwardDiff.Dual(z,(0.5,1.0)) for z in (0.2,0.7)])
            # A plain state with dual-valued array parameters is supported too.
            T=promote_type(typeof(x),eltype(v))
            out,expected=zeros(T,1),zeros(T,1)
            fill!(candidate.scratch.arrays,nothing)
            Base.invokelatest(reference,expected,x,v)
            Base.invokelatest(candidate,out,x,v)
            @test isequal(out,expected)
            @test candidate.scratch.arrays[1] === v
            @test Base.invokelatest(warmed_array_allocations,candidate,out,x,v)==0
        end
    end
    copy=deepcopy(candidate)
    @test copy.scratch.arrays !== candidate.scratch.arrays
    io=IOBuffer();serialize(io,candidate);seekstart(io);restored=deserialize(io)
    @test restored.scratch.arrays !== candidate.scratch.arrays
    out,expected=zeros(1),zeros(1)
    Base.invokelatest(restored,out,0.3,[0.2,0.7])
    Base.invokelatest(reference,expected,0.3,[0.2,0.7])
    @test isequal(out,expected)
    @test_throws ArgumentError Base.invokelatest(candidate,out,0.3,view([0.2,0.7],:))
    @test_throws ArgumentError Base.invokelatest(candidate,out,0.3,Float32[0.2,0.7])
    allocating_fn=:(function (out,x,v)
        a=Base.broadcast(+,v,x)
        b=sin(x)
        c=a[1]+b
        d=c+x
        out[1]=d+a[end]
        out
    end)
    allocating_reference=MTKB.eval_or_rgf(allocating_fn)
    allocating_candidate=MTKB.eval_or_rgf(MTKB._shared_chunk_expr(allocating_fn,types,2,Float64,false,true))
    for x in (0.3,ForwardDiff.Dual(0.3,(1.0,-0.5)))
        out,expected=similar([x]),similar([x]); v=[0.2,0.7]
        Base.invokelatest(allocating_reference,expected,x,v)
        Base.invokelatest(allocating_candidate,out,x,v)
        @test isequal(out,expected)
        @test Base.invokelatest(warmed_array_allocations,allocating_candidate,out,x,v)==
            Base.invokelatest(warmed_array_allocations,allocating_reference,expected,x,v)
    end
    # Stores retain the original object's identity, including aliases and writes.
    alias_fn=:(function (out,v)
        a=identity(v)
        n=length(a)
        a[1]=a[1]+1
        out[1]=a[end]+n
        out
    end)
    alias_ex=MTKB._shared_chunk_expr(alias_fn,Dict{Symbol,Any}(:a=>Vector{Int},:n=>Int),1,Float64,false,true)
    alias_eval=MTKB.eval_or_rgf(alias_ex)
    v=[9007199254740993,9007199254740995];out_int=zeros(Int,1)
    Base.invokelatest(alias_eval,out_int,v)
    @test v[1]==9007199254740994
    @test out_int[1]==9007199254740997
    @test Base.invokelatest(warmed_array_allocations,alias_eval,out_int,v)==0
    # Unknown live containers cannot silently create a nearly-whole helper.
    @test_throws ArgumentError MTKB._shared_chunk_expr(fn,
        Dict{Symbol,Any}(:a=>Any,:b=>Real,:c=>Real,:d=>Real),2,Float64,false,true)
end

@testset "typed isbits references, bounded opaque intervals and aliases" begin
    fn=:(function (out,x,p)
        config=identity(p)
        dims=(length(out),)
        offset=(config.scale,2)
        a=sin(x)
        b=a+x
        c=b-offset[1]*offset[2]
        out[dims[1]]=c+config.scale
        out
    end)
    T=NamedTuple{(:scale,),Tuple{Float64}}
    types=Dict{Symbol,Any}(:config=>T,:dims=>Tuple{Int},:offset=>Tuple{Float64,Int},:a=>Real,:b=>Real,:c=>Real)
    ex=MTKB._shared_chunk_expr(fn,types,2,Float64,false,true)
    candidate=MTKB.eval_or_rgf(ex)
    # Use ordinary Julia for the reference, avoiding RGF interning of mutable literals.
    reference=Core.eval(@__MODULE__,fn)
    @test length(candidate.scratch.objects)==3
    @test all(r->r[]===nothing,candidate.scratch.objects)
    for x in (0.3,ForwardDiff.Dual(0.3,(1.0,-0.5)))
        p=(;scale=0.7);out,expected=similar([x]),similar([x])
        Base.invokelatest(reference,expected,x,p)
        Base.invokelatest(candidate,out,x,p)
        @test isequal(out,expected)
        @test Base.invokelatest(warmed_array_allocations,candidate,out,x,p)==0
    end
    copy=deepcopy(candidate)
    @test all(a!==b for (a,b) in zip(copy.scratch.objects,candidate.scratch.objects))
    io=IOBuffer();serialize(io,candidate);seekstart(io);restored=deserialize(io)
    @test all(a!==b for (a,b) in zip(restored.scratch.objects,candidate.scratch.objects))
    @test !MTKB._chunk_isbits_storage_type(Ptr{Nothing})
    @test !MTKB._chunk_isbits_storage_type(Tuple{Ptr{Nothing}})
    @test MTKB._chunk_isbits_storage_type(T)
    dual_scale=(;scale=ForwardDiff.Dual(0.7,(1.0,-0.5)))
    @test_throws TypeError Base.invokelatest(candidate,[ForwardDiff.Dual(0.0,(0.0,0.0))],0.3,dual_scale)

    # A short opaque interval straddling the target can be preceded by a cut.
    short_opaque=:(function (out,x)
        b=sin(x)
        c=cos(x)
        a=[x]
        d=c+b
        e=a[1]+d
        f=e+b
        out[1]=f
        out
    end)
    opaque_types=Dict{Symbol,Any}(s=>Real for s in (:b,:c,:d,:e,:f))
    bounded=MTKB._shared_chunk_expr(short_opaque,opaque_types,4,Float64,false,true)
    @test MTKB._is_shared_chunk_expr(bounded)
    a,b=zeros(1),zeros(1)
    Base.invokelatest(MTKB.eval_or_rgf(bounded),a,0.3)
    Base.invokelatest(MTKB.eval_or_rgf(short_opaque),b,0.3)
    @test isequal(a,b)
    # An input binding assigned once later is still mutable at the alias point.
    alias=:(function (out,x)
        a=x
        x=x+1
        b=sin(a)
        c=b+x
        out[1]=c
        out
    end)
    alias_types=Dict{Symbol,Any}(s=>Real for s in (:a,:x,:b,:c))
    alias_candidate=MTKB.eval_or_rgf(MTKB._shared_chunk_expr(alias,alias_types,1,Float64,false,true))
    alias_reference=MTKB.eval_or_rgf(alias)
    for x in (0.3,ForwardDiff.Dual(0.3,(1.0,-0.5)))
        a,b=similar([x]),similar([x])
        Base.invokelatest(alias_candidate,a,x)
        Base.invokelatest(alias_reference,b,x)
        @test isequal(a,b)
        @test Base.invokelatest(warmed_array_allocations,alias_candidate,a,x)==0
    end
end

# A runtime callable whose symbolic declaration is a function type, like a cache
# allocator parameter: the declared `FnType` is an empty marker struct.
struct ChunkTestAllocator
    scale::Float64
end
(a::ChunkTestAllocator)(x) = a.scale * x

@testset "callable bindings are opaque across chunk cuts" begin
    FT = MTKB.SU.FnType{Tuple, Any, Any}
    @test !MTKB._chunk_isbits_storage_type(FT)
    @test !MTKB._chunk_isbits_storage_type(typeof(-))
    @test !MTKB._chunk_isbits_storage_type(Tuple{typeof(sin), Float64})
    @test !MTKB._chunk_isbits_storage_type(Type{Float64})
    @test MTKB._chunk_isbits_storage_type(Tuple{Int, Float64})
    n = 60
    syms = [Symbol("##cse#", i) for i in 1:n]
    alloc = Symbol("##cse#alloc")
    body = Any[:(local $(syms[1]) = x + 1), Expr(:local, Expr(:(=), alloc, :(p.alloc)))]
    append!(body, [:(local $(syms[i]) = sin($(syms[i - 1]))) for i in 2:20])
    # The allocator is live across statements where the planner would cut.
    push!(body, :(local $(syms[21]) = $alloc($(syms[20]))))
    append!(body, [:(local $(syms[i]) = sin($(syms[i - 1])) + x) for i in 22:40])
    push!(body, :(local $(syms[41]) = $alloc($(syms[40]))))
    append!(body, [:(local $(syms[i]) = cos($(syms[i - 1])) + x) for i in 42:n])
    push!(body, :(out[1] = $(syms[n])), :out)
    fn = Expr(:function, Expr(:tuple, :out, :x, :p), Expr(:block, body...))
    types = Dict{Symbol, Any}(s => Real for s in syms)
    types[alloc] = FT
    ex = MTKB._shared_chunk_expr(fn, types, 5, Float64, false, false)
    @test MTKB._is_shared_chunk_expr(ex)
    candidate = MTKB.eval_or_rgf(ex)
    reference = MTKB.eval_or_rgf(fn)
    # No typed slot carries the callable between helpers.
    @test isempty(candidate.scratch.objects)
    p = (; alloc = ChunkTestAllocator(0.5))
    for x in (0.3, ForwardDiff.Dual(0.3, (1.0, -0.5)))
        actual, expected = similar([x]), similar([x])
        Base.invokelatest(candidate, actual, x, p)
        Base.invokelatest(reference, expected, x, p)
        @test isequal(actual, expected)
    end
    # Required bounded helpers cannot silently split the allocator's lifetime.
    @test_throws ArgumentError MTKB._shared_chunk_expr(fn, types, 5, Float64, false, true)
end

# SymbolicUtils' allocator protocol, `allocator(reference)(size)`, like a cache
# parameter's `DiffCacheAllocatorAPIWrapper`: the buffer takes the reference's type.
struct ChunkTestBufferAllocator end
(a::ChunkTestBufferAllocator)(reference) = Base.Fix1(a, reference)
(a::ChunkTestBufferAllocator)(reference, sz::NTuple{N, Int}) where {N} = zeros(typeof(reference), sz)

# Array storage that is not an `Array` underneath (as GPU or static arrays), and an allocator of it.
struct ChunkTestOpaqueArray{T, N} <: AbstractArray{T, N}
    data::Array{T, N}
end
Base.size(a::ChunkTestOpaqueArray) = size(a.data)
Base.getindex(a::ChunkTestOpaqueArray, i::Int...) = a.data[i...]
Base.setindex!(a::ChunkTestOpaqueArray, v, i::Int...) = (a.data[i...] = v)
struct ChunkTestOpaqueAllocator end
(a::ChunkTestOpaqueAllocator)(reference) = Base.Fix1(a, reference)
(a::ChunkTestOpaqueAllocator)(reference, sz::NTuple{N, Int}) where {N} =
    ChunkTestOpaqueArray(zeros(typeof(reference), sz))

@testset "allocated buffers keep the allocator's element type across chunk cuts" begin
    n = 60
    syms = [Symbol("##cse#", i) for i in 1:n]
    alloc, fixed, buffer = Symbol("##cse#alloc"), Symbol("##cse#fixed"), Symbol("##cse#buffer")
    fillfn = MTKB.SU.Code.fill_arr!
    body = Any[Expr(:local, Expr(:(=), alloc, :(p.alloc))),
        :(local $fixed = $alloc(u[1])), :(local $buffer = $fixed((3,))),
        # Integer literal contents give the buffer an integer symbolic type.
        :(filled = $fillfn($buffer, Val((3,)), 0, 1, 0)),
        :(local $(syms[1]) = sin(u[1]))]
    append!(body, [:(local $(syms[i]) = sin($(syms[i - 1])) + u[2]) for i in 2:n])
    append!(body, [:(out[1] = filled[2] + $(syms[end])), :(out[2] = $buffer[1] * u[2]), :out])
    fn = Expr(:function, Expr(:tuple, :out, :u, :p), Expr(:block, body...))
    types = Dict{Symbol, Any}(s => Real for s in syms)
    types[alloc] = MTKB.SU.FnType{Tuple, Any, Any}
    types[buffer] = types[:filled] = Vector{Int64}
    ex = MTKB._shared_chunk_expr(fn, types, 10, Float64, false, true)
    @test MTKB._is_shared_chunk_expr(ex)
    candidate, reference = MTKB.eval_or_rgf(ex), MTKB.eval_or_rgf(fn)
    p = (; alloc = ChunkTestBufferAllocator())
    for u in ([0.2, 0.3], ForwardDiff.Dual.([0.2, 0.3], 1.0))
        actual, expected = similar(u), similar(u)
        Base.invokelatest(candidate, actual, u, p)
        Base.invokelatest(reference, expected, u, p)
        @test isequal(actual, expected)
    end
    # Only the buffer and its fill qualify: other integer arrays keep their exact
    # contract, and a one-argument call of an ordinary callable is not a buffer.
    statements = MTKB._chunk_flatten!(Any[], fn.args[2])
    push!(statements, :(local idx = copy(ix)), :(local val = $fixed(u)))
    @test MTKB._chunk_allocated_buffers(statements) == Set([buffer, :filled])
end

@testset "cache allocator buffers cross chunk cuts under AD" begin
    # MTK's own cache allocator: for a dual reference `get_tmp` returns a
    # reinterpreted view of the cache's dual storage, not a dense Array. As in
    # ModelingToolkitTearing, every temporary has its own cache.
    n = 60
    syms = [Symbol("##cse#", i) for i in 1:n]
    alloc, fixed = Symbol("##cse#alloc"), Symbol("##cse#fixed")
    alloc2, fixed2 = Symbol("##cse#alloc2"), Symbol("##cse#fixed2")
    zeroed, buffer = Symbol("##cse#zeroed"), Symbol("##cse#buffer")
    zero_alloc = MTKB.SU.Code.get_allocator_and_fill_zero!
    fillfn = MTKB.SU.Code.fill_arr!
    body = Any[Expr(:local, Expr(:(=), alloc, :(p.alloc))),
        Expr(:local, Expr(:(=), alloc2, :(p.alloc2))),
        :(local $fixed = $alloc(u[1])), :(local $fixed2 = $alloc2(u[1])),
        :(local $zeroed = $zero_alloc($fixed, (2, 2))),
        :(local $buffer = $fixed2((4,))),
        :(filled = $fillfn($buffer, Val((4,)), u[1], 2, u[2], 0)),
        :($zeroed[1, 2] = u[2]),
        :(local $(syms[1]) = sin(u[1]))]
    append!(body, [:(local $(syms[i]) = sin($(syms[i - 1])) + u[2]) for i in 2:n])
    append!(body, [:(out[1] = $zeroed[1, 2] + $zeroed[2, 1] + $(syms[end])),
        :(out[2] = filled[3] * $buffer[2]), :out])
    fn = Expr(:function, Expr(:tuple, :out, :u, :p), Expr(:block, body...))
    types = Dict{Symbol, Any}(s => Real for s in syms)
    types[alloc] = types[alloc2] = MTKB.SU.FnType{Tuple, Any, Any}
    types[zeroed] = Matrix{Real}
    types[buffer] = types[:filled] = Vector{Int64}
    ex = MTKB._shared_chunk_expr(fn, types, 10, Float64, false, true)
    @test MTKB._is_shared_chunk_expr(ex)
    # Only the two allocations take a dense buffer, in the chunked function alone.
    statements = MTKB._chunk_flatten!(Any[], fn.args[2])
    @test MTKB._chunk_allocations(statements) == Set([zeroed, buffer])
    count_dense(x) = x === MTKB._chunk_dense_buffer ? 1 :
        x isa Expr ? sum(count_dense, x.args; init = 0) : 0
    @test count_dense(ex) == 2 && count_dense(fn) == 0
    candidate, reference = MTKB.eval_or_rgf(ex), MTKB.eval_or_rgf(fn)
    wrapper(n) = MTKB.DiffCacheAllocatorAPIWrapper(MTKB.DiffCache(zeros(n)))
    cache() = (; alloc = wrapper(4), alloc2 = wrapper(4))
    for u in ([0.2, 0.3], ForwardDiff.Dual.([0.2, 0.3], (1.0, 0.5)))
        p, q = cache(), cache()
        # The allocator itself is unchanged: a view of the dual storage under AD.
        @test (p.alloc(u[1], (2, 2)) isa Array) == (eltype(u) === Float64)
        actual, expected = similar(u), similar(u)
        Base.invokelatest(candidate, actual, u, p)
        Base.invokelatest(reference, expected, u, q)
        @test isequal(actual, expected)
        # The scalar path keeps writing into the caches themselves, without a copy.
        if eltype(u) === Float64
            @test MTKB.get_tmp(p.alloc.cache, 0.0) == MTKB.get_tmp(q.alloc.cache, 0.0)
            @test MTKB.get_tmp(p.alloc2.cache, 0.0) == MTKB.get_tmp(q.alloc2.cache, 0.0) == [0.2, 2, 0.3, 0]
        end
    end
    # A view of an Array is copied; storage without an Array underneath is an error,
    # never a copy that the function's writes would silently miss.
    v = view(zeros(4), 1:2)
    @test MTKB._chunk_dense_buffer(v) isa Vector{Float64}
    a = zeros(3)
    @test MTKB._chunk_dense_buffer(a) === a
    opaque = ChunkTestOpaqueArray(zeros(2))
    @test_throws ArgumentError MTKB._chunk_dense_buffer(opaque)
    p = (; alloc = ChunkTestOpaqueAllocator(), alloc2 = ChunkTestOpaqueAllocator())
    @test_throws ArgumentError Base.invokelatest(candidate, zeros(2), [0.2, 0.3], p)
end

@testset "cache allocator matrices are concrete and allocation free" begin
    w = MTKB.DiffCacheAllocatorAPIWrapper(MTKB.DiffCache(zeros(6)))
    # the parametric one-argument constructor is still available
    w2 = MTKB.DiffCacheAllocatorAPIWrapper{Float64}(MTKB.DiffCache(zeros(6)))
    @test w2 isa MTKB.DiffCacheAllocatorAPIWrapper{Float64}
    @test w2(1.0, (2, 3)) isa Matrix{Float64} && w2(1.0, (2, 3)) === w2(1.0, (2, 3))
    alloc(w::W, r, sz) where {W} = @allocated w(r, sz)
    A = w(1.0, (2, 3))
    @test A isa Matrix{Float64}
    # The same matrix on every call, sharing the cache's memory, and no allocation once made.
    @test w(1.0, (2, 3)) === A
    @test alloc(w, 1.0, (2, 3)) == 0
    A[2, 3] = 7.0
    @test MTKB.get_tmp(w.cache, 0.0)[6] == 7.0
    @test w(1.0, (3, 2)) isa Matrix{Float64} && size(w(1.0, (3, 2))) == (3, 2)
    @test alloc(w, 1.0, (3, 2)) == 0
    # A vector is the buffer itself.
    @test w(1.0, (6,)) === MTKB.get_tmp(w.cache, 0.0)
    @test alloc(w, 1.0, (6,)) == 0
    # A copy keeps writing into its own buffer, never the original's.
    c = deepcopy(w)
    c(1.0, (2, 3))[1, 1] = -1.0
    @test MTKB.get_tmp(c.cache, 0.0)[1] == -1.0 && MTKB.get_tmp(w.cache, 0.0)[1] == 0.0
    # Under AD, a view of the dual storage, as before.
    d = w(ForwardDiff.Dual(1.0, 1.0), (2, 3))
    @test eltype(d) <: ForwardDiff.Dual && !(d isa Array)
end

@testset "scratch accessors never constant-propagate their slot" begin
    # A const-prop result per literal slot makes inference of large chunked
    # functions quadratic; the result type never depends on the slot.
    for f in (MTKB._read_chunk, MTKB._write_chunk!, MTKB._read_chunk_array,
            MTKB._write_chunk_array!)
        @test all(m -> m.constprop == 0x02, methods(f))
    end
end

@testset "singleton function bindings are substituted across chunk cuts" begin
    # CSE can bind a plain function object (e.g. `-` for a higher-order call).
    # It is stateless, so its uses take the literal and no live interval remains.
    n = 60
    syms = [Symbol("##cse#", i) for i in 1:n]
    minus = Symbol("##cse#minus")
    body = Any[:(local $(syms[1]) = x + 1), Expr(:local, Expr(:(=), minus, -))]
    append!(body, [:(local $(syms[i]) = sin($(syms[i - 1]))) for i in 2:20])
    push!(body, :(local $(syms[21]) = $minus($(syms[20]), x)))
    append!(body, [:(local $(syms[i]) = sin($(syms[i - 1])) + x) for i in 22:58])
    push!(body, :(local $(syms[59]) = map($minus, ($(syms[58]),))[1]))
    push!(body, :(local $(syms[60]) = cos($(syms[59]))))
    push!(body, :(out[1] = $(syms[n])), :out)
    fn = Expr(:function, Expr(:tuple, :out, :x), Expr(:block, body...))
    types = Dict{Symbol, Any}(s => Real for s in syms)
    types[minus] = typeof(-)
    # Strict bounded chunking succeeds: the binding imposes no opaque interval.
    ex = MTKB._shared_chunk_expr(fn, types, 5, Float64, false, true)
    @test MTKB._is_shared_chunk_expr(ex)
    mentions(x) = x === minus || x isa Expr && any(mentions, x.args)
    @test !mentions(ex)
    candidate = MTKB.eval_or_rgf(ex)
    reference = MTKB.eval_or_rgf(fn)
    @test isempty(candidate.scratch.objects)
    for x in (0.3, ForwardDiff.Dual(0.3, (1.0, -0.5)))
        actual, expected = similar([x]), similar([x])
        Base.invokelatest(candidate, actual, x)
        Base.invokelatest(reference, expected, x)
        @test isequal(actual, expected)
    end
    # A function binding whose value is not a singleton literal stays opaque.
    closure = Symbol("##cse#closure")
    body2 = copy(body)
    body2[2] = Expr(:local, Expr(:(=), closure, :(y -> y - x)))
    body2 = [MTKB._chunk_replace(s, Dict(minus => closure)) for s in body2]
    fn2 = Expr(:function, fn.args[1], Expr(:block, body2...))
    types2 = delete!(copy(types), minus)
    types2[closure] = Function
    @test_throws ArgumentError MTKB._shared_chunk_expr(fn2, types2, 5, Float64, false, true)
end

@testset "global aliases keep their value across effects" begin
    scope=Module(gensym(:GlobalAliasScope))
    Core.eval(scope,:(binding=0.3))
    Core.eval(scope,:(calls=0))
    Core.eval(scope,:(function mutate!(); global binding=1.3; global calls+=1; nothing; end))
    fn=:(function (out,x)
        a=binding
        mutate!()
        b=sin(a)+x
        c=b+x
        out[1]=c
        out
    end)
    types=Dict{Symbol,Any}(:a=>Real,:b=>Real,:c=>Real)
    candidate=Core.eval(scope,MTKB._shared_chunk_expr(fn,types,1,Float64,false,true))
    reference=Core.eval(scope,fn)
    actual,expected=zeros(1),zeros(1)
    Base.invokelatest(reference,expected,0.2)
    Core.eval(scope,:(binding=0.3));Core.eval(scope,:(calls=0))
    Base.invokelatest(candidate,actual,0.2)
    @test isequal(actual,expected)
    @test getfield(scope,:calls)==1
end
# Count each lowered method independently, including nested anonymous helpers.
function chunk_method_sizes(x, sizes=Int[])
    if x isa Core.CodeInfo
        push!(sizes, length(x.code))
        foreach(a -> chunk_method_sizes(a, sizes), x.code)
    elseif x isa Expr
        foreach(a -> chunk_method_sizes(a, sizes), x.args)
    elseif x isa QuoteNode
        chunk_method_sizes(x.value, sizes)
    end
    return sizes
end

@testset "private array element type is rematerialized across fill chunks" begin
    n = 1000
    a = Symbol("##cse#1")
    fn = Expr(:function, Expr(:tuple, :out, :u), Expr(:block,
        :(local $a = u[1] + 1), :(buffer = zeros(eltype(u), $n)), :(T = $(eltype)(buffer)),
        [:(buffer[$i] = convert(T, $a + $i)) for i in 1:n]...,
        :(local result = buffer), :(copyto!(out, result))))
    types = Dict{Symbol, Any}(a => Real, :result => Vector{Real})
    ex = MTKB._shared_chunk_expr(fn, types, 50, Float64, false, true)
    @test MTKB._is_shared_chunk_expr(ex)
    @test maximum(chunk_method_sizes(Meta.lower(Main, ex.args[2]))) < 20000
    f, ref = MTKB.eval_or_rgf(ex), MTKB.eval_or_rgf(fn)
    for u in ([0.2], ForwardDiff.Dual.([0.2], 1.0))
        out, original = similar(u, n), similar(u, n)
        @test isequal(f(out, u), ref(original, u))
    end
    # Reassignment of the array binding must keep the original snapshot of T.
    repeated = deepcopy(fn)
    insert!(repeated.args[2].args, 4, :(buffer = zeros(eltype(u), $n)))
    @test_throws ArgumentError MTKB._shared_chunk_expr(repeated, types, 50, Float64, false, true)
end

@testset "parent passes grouped wrapper bindings" begin
    n, width = 2000, 64
    syms = [Symbol("##cse#", i) for i in 1:n]
    bindings = [Symbol(:binding_, i) for i in 1:width]
    body = Any[:($(bindings[i]) = u[$i]) for i in 1:width]
    push!(body, :(local $(syms[1]) = u[1]))
    append!(body, [:(local $(syms[i]) = $(syms[i-1]) + $(bindings[mod1(i,width)])) for i in 2:n])
    push!(body, :(out[1] = $(syms[end])))
    fn = Expr(:function, Expr(:tuple, :out, :u), Expr(:block, body...))
    types = Dict(s => Real for s in syms)
    for target in (50, 100, 250)
        ex = MTKB._shared_chunk_expr(fn, types, target, Float64, false, true)
        @test MTKB._is_shared_chunk_expr(ex)
        @test maximum(chunk_method_sizes(Meta.lower(Main, ex.args[2]))) < 20000
        calls = filter(x -> Meta.isexpr(x, :call) && Meta.isexpr(x.args[1], :function), ex.args[2].args[2].args)
        @test all(x -> length(x.args) == 5, calls) # helper, scratch, out, u, bindings
        candidate, reference = MTKB.eval_or_rgf(ex), MTKB.eval_or_rgf(fn)
        actual, expected = zeros(1), zeros(1)
        u = collect(1.0:width)
        @test isequal(candidate(actual, u), reference(expected, u))
    end
end

@testset "private mutating array return retains destination type" begin
    n = 200
    syms = [Symbol("##cse#",i) for i in 1:n]
    fillfn = MTKB.SU.Code.fill_arr!
    body = Any[:(local $(syms[1]) = copy(u)),
        :(filled = $fillfn($(syms[1]), Val((2,)), u[1]+1, u[2]-1)),
        :(local $(syms[2]) = sin(u[1]))]
    append!(body, [:(local $(syms[i]) = sin($(syms[i-1])) + u[2]) for i in 3:n])
    append!(body, [:(out[1] = filled[1] + $(syms[end])),
        :(out[2] = filled[2] - $(syms[end])), Expr(:tuple,:out,syms[1],:filled)])
    fn = Expr(:function, Expr(:tuple,:out,:u), Expr(:block,body...))
    types = Dict{Symbol,Any}(s=>Real for s in syms)
    types[syms[1]] = Vector{Real}
    ex = MTKB._shared_chunk_expr(fn,types,20,Float64,false,true)
    @test MTKB._is_shared_chunk_expr(ex)
    # The fill is written out as one store per value, without a vararg call.
    fill_calls(x) = x isa Expr ? Int(x.head===:call && x.args[1]===fillfn) +
        sum(fill_calls,x.args;init=0) : 0
    @test fill_calls(fn) == 1 && fill_calls(ex) == 0
    candidate, reference = MTKB.eval_or_rgf(ex), MTKB.eval_or_rgf(fn)
    for u in ([0.2,0.3],ForwardDiff.Dual.([0.2,0.3],1.0))
        actual = candidate(similar(u),u)
        expected = reference(similar(u),u)
        @test isequal(actual[1],expected[1])
        @test actual[2] === actual[3]
    end
end

@testset "literal reference bindings preserve identity and mutation order" begin
    n=200
    syms=[Symbol("##cse#",i) for i in 1:n]
    literal=Ref(10.0)
    model=Symbol("##cse#literal_model")
    body=Any[:(local $(syms[1]) = begin $literal[] += 1; u[1]; end),
        Expr(:local,Expr(:(=),model,literal))]
    append!(body,[:(local $(syms[i]) = sin($(syms[i-1])) + u[2]) for i in 2:n])
    append!(body,[:(out[1] = $(syms[end]) + $model[]),Expr(:tuple,:out,model)])
    fn=Expr(:function,Expr(:tuple,:out,:u),Expr(:block,body...))
    types=Dict{Symbol,Any}(s=>Real for s in syms)
    types[model]=typeof(literal)
    ex=MTKB._shared_chunk_expr(fn,types,20,Float64,false,true)
    @test MTKB._is_shared_chunk_expr(ex)
    candidate=MTKB.eval_or_rgf(ex)
    # Use ordinary Julia for the reference, avoiding RGF interning of mutable literals.
    reference=Core.eval(@__MODULE__,fn)
    for u in ([0.2,0.3],ForwardDiff.Dual.([0.2,0.3],1.0))
        literal[]=10.0
        expected=copy(Base.invokelatest(reference,similar(u,1),u)[1])
        expected_state=literal[]
        literal[]=10.0
        actual=candidate(similar(u,1),u)
        @test isequal(actual[1],expected)
        @test actual[2] === literal
        @test literal[] == expected_state == 11.0
    end
    # The implicit return of a literal assignment retains that exact object.
    returning=Expr(:function,fn.args[1],Expr(:block,body[1:end-1]...,
        Expr(:(=),Symbol("##cse#returned_literal"),literal)))
    f=MTKB.eval_or_rgf(MTKB._shared_chunk_expr(returning,types,20,Float64,false,true))
    @test f(zeros(1),[0.2,0.3]) === literal
end

# A function of `leading` and `n` values whose body is the chunk emitter's code for
# `f(leading..., x1, ..., xn)`.
function chunk_emitted(f, leading, n)
    xs = [Symbol(:x, i) for i in 1:n]
    call = Expr(:call, f, leading..., xs...)
    params = [a for a in leading if a isa Symbol]
    body = MTKB._chunk_nary_call(call, :s, Dict())
    return Core.eval(@__MODULE__, Expr(:function, Expr(:tuple, params..., xs...), body))
end

@testset "chunk array literal preserves array_literal semantics" begin
    lit = MTKB.SU.array_literal
    d = ForwardDiff.Dual(0.5, (1.0, 2.0))
    cases = Any[((3,), (1, 2.0, 3)), ((2, 2), (1.0, d, 3, 4.0)), ((2,), (d, d)),
        ((1, 3), (1, 2, 3)), ((40,), Tuple(Any[isodd(i) ? i : float(i) for i in 1:40])),
        ((5, 8), Tuple(Any[i == 17 ? d : float(i) for i in 1:40])), ((0,), ())]
    for (sz, args) in cases
        expected = lit(sz, args...)
        actual = Base.invokelatest(chunk_emitted(lit, [:sz], length(args)), sz, args...)
        @test typeof(actual) === typeof(expected)
        @test isequal(actual, expected)
    end
    @test_throws DimensionMismatch Base.invokelatest(chunk_emitted(lit, [:sz], 3), (2, 2), 1.0, 2.0, 3.0)
    # The emitter writes array literals out, binding the size and values in order.
    ex = MTKB._chunk_nary_call(:($lit((2,), f(x), g(x))), :s, Dict())
    @test Meta.isexpr(ex, :let)
    @test [b.args[2] for b in ex.args[1].args] == [:((2,)), :(f(x)), :(g(x))]
end

@testset "ordinary fill preserves primitive semantics" begin
    fillfn=MTKB.SU.Code.fill_arr!
    for shape in ((3,),(2,2),(0,))
        n=prod(shape)
        a=zeros(shape); b=copy(a)
        values=ntuple(i->i,n)
        f=chunk_emitted(fillfn,[:a,:(Val($shape))],n)
        @test Base.invokelatest(f,a,values...) === a
        @test fillfn(b,Val(shape),values...) === b
        @test a == b
    end
    # Every value is evaluated, in order, before the first store.
    effects=Int[]
    value(i)=(push!(effects,i);Float64(i))
    call=:($fillfn(a,Val((3,)),value(1),value(2),value(3)))
    g=Core.eval(@__MODULE__,:((a,value)->$(MTKB._chunk_nary_call(call,:s,Dict()))))
    a=zeros(3)
    @test Base.invokelatest(g,a,value) === a
    @test effects == [1,2,3]
    @test a == [1,2,3]
    @test_throws ArgumentError MTKB._chunk_nary_call(:($fillfn(a,Val((3,)),1,2,3,4)),:s,Dict())
    short=zeros(2)
    @test_throws BoundsError Base.invokelatest(chunk_emitted(fillfn,[:a,:(Val((3,)))],3),short,1,2,3)
    @test short == [1,2]
    # Values of a small union type are stored without boxing.
    call=:($fillfn(a,Val((2,2)),v[1],v[2],v[3],v[4]))
    h=Core.eval(@__MODULE__,:((a,v)->$(MTKB._chunk_nary_call(call,:s,Dict()))))
    v=Union{Float64,Int}[1.0,2,3.0,4]
    a=zeros(2,2)
    @test Base.invokelatest(warmed_allocations,h,a,v) == 0
    @test a == [1.0 3.0; 2.0 4.0]
end

@testset "by-value array constructors take concrete arguments under AD" begin
    # e.g. a static vector built from scalars, some of which are duals under AD
    struct ValVec3{E} <: AbstractVector{E}
        data::NTuple{3, E}
    end
    ValVec3(xs...) = ValVec3{promote_type(map(typeof, xs)...)}(promote(xs...))
    Base.size(::ValVec3) = (3,)
    Base.getindex(v::ValVec3, i::Int) = v.data[i]
    fn = :(function (out, x, p)
        local var"##cse#1" = sin(x)
        local var"##cse#2" = cos(p)
        local var"##cse#3" = x * p
        local var"##cse#4" = $ValVec3(var"##cse#1", var"##cse#2", 0)
        local var"##cse#5" = sin(var"##cse#3")
        local var"##cse#6" = var"##cse#5" + var"##cse#2"
        local var"##cse#7" = sum(var"##cse#4") + var"##cse#6"
        out[1] = var"##cse#7" + $ValVec3(var"##cse#2", var"##cse#2", var"##cse#6")[3]
        out
    end)
    types = Dict{Symbol, Any}(Symbol("##cse#", i) => Real for i in (1, 2, 3, 5, 6, 7))
    types[Symbol("##cse#4")] = ValVec3
    chunked = MTKB._shared_chunk_expr(fn, types, 1, Float64, false, true)
    @test occursin("_chunk_ad_real", string(chunked))
    reference = MTKB.eval_or_rgf(fn)
    f = MTKB.eval_or_rgf(chunked)
    for x in (0.3, ForwardDiff.Dual(0.3, (1.0, 2.0)))
        out, expected = similar([x]), similar([x])
        Base.invokelatest(reference, expected, x, 0.7)
        Base.invokelatest(f, out, x, 0.7)
        @test isequal(out, expected)
        @test Base.invokelatest(warmed_allocations, f, out, x, 0.7) == 0
    end
end

@testset "by-value array constructors keep integer and Bool arguments under AD" begin
    # e.g. an `SVector{2, Bool}` of flags and a pair of indices: under AD only the arguments whose
    # codegen symtype is not an integer become duals; these constructors take none.
    struct FlagPair{E} <: AbstractVector{E}
        data::NTuple{2, E}
    end
    FlagPair(a::Bool, b::Bool) = FlagPair{Bool}((a, b))
    Base.size(::FlagPair) = (2,)
    Base.getindex(v::FlagPair, i::Int) = v.data[i]
    struct IndexPair{E} <: AbstractVector{E}
        data::NTuple{2, E}
    end
    IndexPair(i::Int, j::Int) = IndexPair{Int}((i, j))
    Base.size(::IndexPair) = (2,)
    Base.getindex(v::IndexPair, i::Int) = v.data[i]
    struct RealVec4{E} <: AbstractVector{E}
        data::NTuple{4, E}
    end
    RealVec4(xs...) = RealVec4{promote_type(map(typeof, xs)...)}(promote(xs...))
    Base.size(::RealVec4) = (4,)
    Base.getindex(v::RealVec4, i::Int) = v.data[i]
    fn = :(function (out, x, p, n)
        local var"##cse#1" = x > p
        local var"##cse#2" = $FlagPair(var"##cse#1", true)
        local var"##cse#3" = ifelse(var"##cse#2"[1], sin(x) * p, -(sin(x) * p))
        local var"##cse#4" = $IndexPair(n, 2)
        local var"##cse#5" = var"##cse#3" * sum(var"##cse#4")
        local var"##cse#6" = $ValVec3(var"##cse#5", p, n)
        out[1] = sum(var"##cse#6")
        out
    end)
    # `n` is an integer argument: its symtype keeps it out of the dual conversion.
    types = Dict{Symbol, Any}(:n => Int, Symbol("##cse#1") => Bool, Symbol("##cse#2") => FlagPair,
        Symbol("##cse#3") => Real, Symbol("##cse#4") => IndexPair, Symbol("##cse#5") => Real,
        Symbol("##cse#6") => ValVec3)
    # Chunked, but not strictly: a constructor binding stays within the chunk of its use.
    chunked = MTKB._shared_chunk_expr(fn, types, 1, Float64, false, false)
    @test occursin("_chunk_ad_real", string(chunked))
    reference = MTKB.eval_or_rgf(fn)
    f = MTKB.eval_or_rgf(chunked)
    for x in (0.3, 0.9, ForwardDiff.Dual(0.3, (1.0, 2.0)), ForwardDiff.Dual(0.9, (1.0, 2.0)))
        out, expected = similar([x]), similar([x])
        Base.invokelatest(reference, expected, x, 0.7, 3)
        Base.invokelatest(f, out, x, 0.7, 3)
        @test isequal(out, expected)
        @test Base.invokelatest(warmed_allocations, f, out, x, 0.7, 3) == 0
    end

    # The constructor's operands as written: an integer-symtype argument and integer literals are
    # passed as they are, every other operand through `_chunk_ad_real`.
    scratch = MTKB.SharedChunkScratch{ForwardDiff.Dual{Nothing, Float64, 2}, Nothing}(nothing)
    call = MTKB._chunk_nary_call(:($IndexPair(n, 2)), :s, Dict(), Dict{Symbol, Any}(:n => Int))
    @test !occursin("_chunk_ad_real", string(call))
    call = MTKB._chunk_nary_call(:($ValVec3(y, 2, n)), :s, Dict(), Dict{Symbol, Any}(:n => Int, :y => Real))
    @test count("_chunk_ad_real", string(call)) == 1
    # Only symbols and literals have a known type: a compound operand is converted even when it is
    # an integer. Generated code binds each IR node to a local, so it has none; if that
    # changes, an integer-only constructor would be given a dual here.
    @test MTKB._chunk_integer_operand(:n, Dict{Symbol, Any}(:n => Int))
    @test MTKB._chunk_integer_operand(true, Dict{Symbol, Any}())
    @test !MTKB._chunk_integer_operand(:(n + 1), Dict{Symbol, Any}(:n => Int))
    call = MTKB._chunk_nary_call(:($IndexPair(n + 1, 2)), :s, Dict(), Dict{Symbol, Any}(:n => Int))
    @test count("_chunk_ad_real", string(call)) == 1
    # A real operand is converted by its symtype, also when it holds an `Int` at run time: each
    # `ifelse` below is an `Int` on one branch and a dual on the other. Left as `Union{Int, Dual}`,
    # four of them would exceed union splitting (a dynamic dispatch, which allocates and which
    # trimming rejects); converted, the call is concrete.
    fn4 = :(function (out, x, p)
        local var"##cse#1" = x > p
        local var"##cse#2" = sin(x) * p
        local var"##cse#3" = cos(x) * p
        local var"##cse#4" = $RealVec4(ifelse(var"##cse#1", 0, var"##cse#2"), ifelse(var"##cse#1", 1, var"##cse#3"),
            ifelse(var"##cse#1", 2, var"##cse#2" * p), ifelse(var"##cse#1", 3, var"##cse#3" * p))
        local var"##cse#5" = sum(var"##cse#4") * p
        out[1] = var"##cse#5" + var"##cse#2"
        out
    end)
    types4 = Dict{Symbol, Any}(Symbol("##cse#1") => Bool, Symbol("##cse#2") => Real, Symbol("##cse#3") => Real,
        Symbol("##cse#4") => RealVec4, Symbol("##cse#5") => Real)
    chunked4 = MTKB._shared_chunk_expr(fn4, types4, 1, Float64, false, false)
    @test count("_chunk_ad_real", string(chunked4)) == 4
    reference4 = MTKB.eval_or_rgf(fn4)
    f4 = MTKB.eval_or_rgf(chunked4)
    for x in (ForwardDiff.Dual(0.3, (1.0, 2.0)), ForwardDiff.Dual(0.9, (1.0, 2.0)))
        out, expected = similar([x]), similar([x])
        Base.invokelatest(reference4, expected, x, 0.7)
        Base.invokelatest(f4, out, x, 0.7)
        @test isequal(out, expected)
        @test Base.invokelatest(warmed_allocations, f4, out, x, 0.7) == 0
    end

    D2 = ForwardDiff.Dual{Nothing, Float64, 2}
    @test MTKB._chunk_ad_real(scratch, 3) === D2(3)
    @test MTKB._chunk_ad_real(scratch, 0.5) === D2(0.5)
    @test MTKB._chunk_ad_real(scratch, ForwardDiff.Dual{Nothing}(0.5, 1.0, 2.0)) === ForwardDiff.Dual{Nothing}(0.5, 1.0, 2.0)
    @test MTKB._chunk_ad_real(MTKB.SharedChunkScratch{Nothing, Nothing}(nothing), 3) === 3
end

@testset "copy gives an evaluator with scratch of its own" begin
    fn=:(function (out,x,p)
        config=identity(p)
        dims=(length(out),)
        offset=(config.scale,2)
        a=sin(x)
        b=a+x
        c=b-offset[1]*offset[2]
        out[dims[1]]=c+config.scale
        out
    end)
    T=NamedTuple{(:scale,),Tuple{Float64}}
    types=Dict{Symbol,Any}(:config=>T,:dims=>Tuple{Int},:offset=>Tuple{Float64,Int},:a=>Real,:b=>Real,:c=>Real)
    f=MTKB.eval_or_rgf(MTKB._shared_chunk_expr(fn,types,2,Float64,false,true))
    reference=Core.eval(@__MODULE__,fn)
    g=copy(f)
    # The same evaluator and scratch type, with buffers of its own of the same sizes.
    @test typeof(g)===typeof(f)
    @test g.f===f.f
    @test !isempty(f.scratch.real)
    # `_fresh_chunk_scratch` builds each field by name: the scratch has exactly these, so a field
    # added to it fails here until the copy makes it too. Every field of the copy is its own.
    @test fieldnames(typeof(f.scratch))==(:real,:partials,:dual,:int,:bool,:arrays,:objects)
    @test fieldnames(typeof(g.scratch))==fieldnames(typeof(f.scratch))
    for k in fieldnames(typeof(f.scratch))
        a,b=getfield(g.scratch,k),getfield(f.scratch,k)
        @test length(a)==length(b) && (!(a isa AbstractArray) || size(a)==size(b))
        @test a!==b
    end
    @test length(g.scratch.objects)==length(f.scratch.objects)==3
    @test all(a!==b for (a,b) in zip(g.scratch.objects,f.scratch.objects))
    # Calls of the two interleaved, at different points: each equals the reference, and a call of
    # one leaves the other's scratch as it was.
    for (x,y) in ((0.3,-1.1),(ForwardDiff.Dual(0.3,(1.0,-0.5)),ForwardDiff.Dual(-1.1,(0.5,2.0))))
        p,q=(;scale=0.7),(;scale=-0.2)
        a,b,ea,eb=similar([x]),similar([y]),similar([x]),similar([y])
        Base.invokelatest(reference,ea,x,p)
        Base.invokelatest(reference,eb,y,q)
        Base.invokelatest(f,a,x,p)
        real_f,partials_f=copy(f.scratch.real),copy(f.scratch.partials)
        Base.invokelatest(g,b,y,q)
        @test f.scratch.real==real_f && f.scratch.partials==partials_f
        @test g.scratch.real!=real_f
        Base.invokelatest(f,a,x,p)
        @test isequal(a,ea) && isequal(b,eb)
        @test Base.invokelatest(warmed_array_allocations,g,b,y,q)==0
    end
end

@testset "integer and Bool values of real temporaries cross a cut" begin
    # `ifelse(c, 0, x)`: a real-symtype temporary that holds an `Int` (or a `Bool`) on one
    # branch, live across a cut. It is stored as the base type, exactly.
    fn = :(function (out, x, p)
        local var"##cse#1" = x > p
        local var"##cse#2" = ifelse(var"##cse#1", 0, sin(x))
        local var"##cse#3" = ifelse(var"##cse#1", true, cos(x))
        local var"##cse#4" = sin(p) * p
        local var"##cse#5" = var"##cse#4" + p
        out[1] = var"##cse#2" + var"##cse#5"
        out[2] = var"##cse#3" * var"##cse#5"
        out
    end)
    types = Dict{Symbol, Any}(Symbol("##cse#1") => Bool, Symbol("##cse#2") => Real,
        Symbol("##cse#3") => Real, Symbol("##cse#4") => Real, Symbol("##cse#5") => Real)
    chunked = MTKB._shared_chunk_expr(fn, types, 1, Float64, false, true)
    @test MTKB._is_shared_chunk_expr(chunked)
    reference = MTKB.eval_or_rgf(fn)
    f = MTKB.eval_or_rgf(chunked)
    for x in (0.9, 0.3, ForwardDiff.Dual(0.9, (1.0, 2.0)), ForwardDiff.Dual(0.3, (1.0, 2.0)))
        out, expected = zeros(typeof(x), 2), zeros(typeof(x), 2)
        Base.invokelatest(reference, expected, x, 0.7)
        Base.invokelatest(f, out, x, 0.7)
        @test isequal(out, expected)
    end

    # The conversion itself: integers and Bools (an `InexactError` when the base type cannot
    # hold the integer exactly) and floats that widen to the base type. Anything else, a
    # float that would narrow included, is a `TypeError`.
    data = (; real = zeros(1), partials = zeros(2, 1), dual = zeros(Bool, 1))
    s = MTKB.SharedChunkScratch{ForwardDiff.Dual{Nothing, Float64, 2}, typeof(data)}(data)
    MTKB._write_chunk!(s, 1, 3)
    @test MTKB._read_chunk(s, 1) === 3.0
    MTKB._write_chunk!(s, 1, true)
    @test MTKB._read_chunk(s, 1) === 1.0
    MTKB._write_chunk!(s, 1, 0.5f0)
    @test MTKB._read_chunk(s, 1) === 0.5
    MTKB._write_chunk!(s, 1, NaN32)
    @test isnan(MTKB._read_chunk(s, 1))
    MTKB._write_chunk!(s, 1, ForwardDiff.Dual{Nothing}(0.5, 1.0, 2.0))
    @test MTKB._read_chunk(s, 1) === ForwardDiff.Dual{Nothing}(0.5, 1.0, 2.0)
    data32 = (; real = zeros(Float32, 1), partials = zeros(Float32, 2, 1), dual = zeros(Bool, 1))
    s32 = MTKB.SharedChunkScratch{Nothing, typeof(data32)}(data32)
    MTKB._write_chunk!(s32, 1, 2)
    @test MTKB._read_chunk(s32, 1) === 2.0f0
    MTKB._write_chunk!(s32, 1, Float16(0.5))
    @test MTKB._read_chunk(s32, 1) === 0.5f0
    @test_throws InexactError MTKB._write_chunk!(s32, 1, 2^30 + 1)
    # narrowing floats, even when exact, and other real types are rejected
    @test_throws TypeError MTKB._write_chunk!(s32, 1, 0.5)
    @test_throws TypeError MTKB._write_chunk!(s32, 1, 0.1)
    @test_throws TypeError MTKB._write_chunk!(s, 1, big(0.5))
    @test_throws TypeError MTKB._write_chunk!(s, 1, 1 // 2)
    @test_throws TypeError MTKB._write_chunk!(s, 1, ForwardDiff.Dual{Nothing}(0.5, 1.0))
    # a Bool is stored as 0.0/1.0, without its strong-zero behaviour
    MTKB._write_chunk!(s, 1, false)
    @test MTKB._read_chunk(s, 1) === 0.0 && isnan(MTKB._read_chunk(s, 1) * NaN)
end

@testset "chunk scratch is built without evaluating code" begin
    fn = :(function (out, x, p)
        a = sin(x)
        b = a * p
        c = cos(b) + a
        out[1] = c
        out
    end)
    types = Dict{Symbol, Any}(:a => Real, :b => Real, :c => Real)
    chunked = MTKB._shared_chunk_expr(fn, types, 1, Float32, false, true)
    scratch_expr = chunked.args[3]
    @test Meta.isexpr(scratch_expr, :call)
    @test scratch_expr.args[1] === GlobalRef(MTKB, :_make_chunk_scratch)
    @test all(a -> a isa Union{Type, Int, Tuple}, scratch_expr.args[2:end])
    @test MTKB._chunk_scratch_from_expr(scratch_expr).real isa Vector{Float32}
    @test_throws ArgumentError MTKB._chunk_scratch_from_expr(:(error("not a scratch")))
    # The object slot types are one `Tuple` type, so the scratch's type is inferred from the
    # call's types alone. A tuple of type values is a tuple of `DataType`s to inference, and
    # each slot's `Ref` would be built dynamically, which trimming rejects.
    @test scratch_expr.args[end] === Tuple{}
    slot_types = Tuple{Int, Vector{Float64}, Union{Symbol, String}}
    @test isconcretetype(Base.infer_return_type(MTKB._make_chunk_scratch,
        Tuple{Type{Float64}, Int, Int, Int, Int, Int, Type{slot_types}}))
    objects = MTKB._make_chunk_scratch(Float64, 15, 2, 0, 0, 0, slot_types).objects
    @test objects isa Tuple{Base.RefValue{Union{Nothing, Int}}, Base.RefValue{Union{Nothing, Vector{Float64}}},
        Base.RefValue{Union{Nothing, Symbol, String}}}
    @test all(r -> r[] === nothing, objects)
    @test MTKB._make_chunk_scratch(Float64, 15, 2, 0, 0, 0, Tuple{}).objects === ()
    # Evaluated into another module, as a generated function, each evaluation has its own scratch.
    f = MTKB.eval_or_rgf(chunked; eval_expression = true, eval_module = ChunkEvalTarget)
    g = MTKB.eval_or_rgf(chunked; eval_expression = false, eval_module = ChunkEvalTarget)
    h = MTKB.eval_or_rgf(chunked; eval_expression = false, eval_module = ChunkEvalTarget)
    @test f isa MTKB.SharedChunkFunction && g isa MTKB.SharedChunkFunction
    @test f.scratch.real isa Vector{Float32}
    @test g.scratch.real !== h.scratch.real
    reference = MTKB.eval_or_rgf(fn)
    for x in (0.3f0, ForwardDiff.Dual(0.3f0, 1.0f0))
        out, expected = similar([x]), similar([x])
        Base.invokelatest(reference, expected, x, 0.7f0)
        for e in (f, g)
            Base.invokelatest(e, out, x, 0.7f0)
            @test isequal(out, expected)
        end
    end
end

@testset "deepcopy records chunked evaluators and their wrappers" begin
    fn = :(function (out, x, p)
        a = sin(x)
        b = a * p
        c = cos(b) + a
        out[1] = c
        out
    end)
    types = Dict{Symbol, Any}(:a => Real, :b => Real, :c => Real)
    f = MTKB.eval_or_rgf(MTKB._shared_chunk_expr(fn, types, 1, Float64, false, true))
    @test f isa MTKB.SharedChunkFunction
    # An evaluator reached twice is copied once, with scratch of its own.
    a, b = deepcopy((f, f))
    @test a === b
    @test a.scratch.real !== f.scratch.real && a.f === f.f
    # A wrapper of a chunked evaluator is copied and recorded, so the copies stay shared.
    gfw = MTKB.GeneratedFunctionWrapper{(2, 3, true)}(f, f)
    w1, w2 = deepcopy((gfw, gfw))
    @test w1 === w2 && w1 !== gfw
    @test w1.f_oop === w1.f_iip
    @test w1.f_iip.scratch.real !== f.scratch.real
    # A wrapper of stateless functions is itself.
    plain = MTKB.GeneratedFunctionWrapper{(2, 3, true)}(sin, cos)
    @test deepcopy(plain) === plain
    @test deepcopy((plain, plain)) === (plain, plain)
end

@testset "a constructor with a concrete non-dual eltype converts its own operands" begin
    # `SVector{3, Float64}` of parameter-only operands, used under a dual state: lifting the
    # operands to the dual type would make the constructor throw.
    fn = :(function (out, x, p)
        local var"##cse#1" = sin(p)
        local var"##cse#2" = cos(p)
        local var"##cse#3" = $(SVector{3, Float64})(var"##cse#1", var"##cse#2", p)
        local var"##cse#4" = sin(x) * var"##cse#1"
        local var"##cse#5" = var"##cse#4" + sum(var"##cse#3")
        out[1] = var"##cse#5" * var"##cse#3"[2]
        out
    end)
    types = Dict{Symbol, Any}(Symbol("##cse#", i) => Real for i in (1, 2, 4, 5))
    types[Symbol("##cse#3")] = SVector{3, Float64}
    chunked = MTKB._shared_chunk_expr(fn, types, 1, Float64, false, false)
    @test MTKB._is_shared_chunk_expr(chunked)
    @test !occursin("_chunk_ad_real", string(chunked))
    # A constructor without a concrete eltype still lifts its operands.
    call = MTKB._chunk_nary_call(:($(SVector{3})(y, 2.0, y)), :s, Dict(), Dict{Symbol, Any}(:y => Real))
    @test count("_chunk_ad_real", string(call)) == 3
    reference = MTKB.eval_or_rgf(fn)
    f = MTKB.eval_or_rgf(chunked)
    jac(e, x) = ForwardDiff.derivative(x -> Base.invokelatest(e, zeros(typeof(x), 1), x, 0.7)[1], x)
    for x in (0.3, -1.2)
        @test isequal(jac(f, x), jac(reference, x))
        out, expected = zeros(1), zeros(1)
        Base.invokelatest(reference, expected, x, 0.7)
        Base.invokelatest(f, out, x, 0.7)
        @test isequal(out, expected)
    end
end

@testset "a rematerialized constructor in last position is still returned" begin
    # The final statement binds a by-value constructor that is rematerialized at its uses; it
    # is removed from the statements, so its value is returned in its place.
    fn = :(function (x, p)
        local var"##cse#1" = sin(x)
        local var"##cse#2" = var"##cse#1" * p
        local var"##cse#3" = cos(var"##cse#2") + var"##cse#1"
        local var"##cse#4" = $(SVector{3})(var"##cse#1", var"##cse#2", var"##cse#3")
    end)
    types = Dict{Symbol, Any}(Symbol("##cse#", i) => Real for i in 1:3)
    types[Symbol("##cse#4")] = SVector{3}
    chunked = MTKB._shared_chunk_expr(fn, types, 1, Float64, false, true)
    @test MTKB._is_shared_chunk_expr(chunked)
    reference = MTKB.eval_or_rgf(fn)
    f = MTKB.eval_or_rgf(chunked)
    for x in (0.3, ForwardDiff.Dual(0.3, (1.0, 2.0)))
        expected = Base.invokelatest(reference, x, 0.7)
        @test expected isa SVector{3}
        @test isequal(Base.invokelatest(f, x, 0.7), expected)
    end
end

@testset "definition forms the planner does not track are not partitioned" begin
    ok = MTKB._chunk_definitions_supported
    @test ok(:(a = sin(x)))
    @test ok(:(local a = sin(x)))
    @test ok(:(local a))
    @test ok(:(out[1] = a))
    @test ok(:(c.x = a))
    @test ok(:(map(function (y) z = y; z end, v)))
    @test ok(:(map(y -> (z = y; z), v)))
    @test ok(:(for i in 1:3; out[i] = i; end))
    @test ok(:(let q = 1; q + 1 end))
    @test ok(:([y for y in v]))
    @test !ok(:((a, b) = t))
    @test !ok(:(local a, b))
    @test !ok(:(local (a, b) = t))
    @test !ok(:(a::Float64 = x))
    @test !ok(:(function g(y) y end))
    @test !ok(:(g(y) = y))
    @test !ok(:(const a = 1))
    @test !ok(:(global a = 1))
    @test !ok(:(for i in 1:3; (a, b) = (i, i); end))
    @test !ok(:(begin a = 1; begin (b, c) = t end end))
    # updating assignments rebind a plain variable; of an element or a field they mutate
    for ex in (:(a += x), :(a -= x), :(a *= x), :(a /= x), :(a ^= 2), :(a |= x), :(a &= x), :(a %= 2),
            :(a <<= 1), :(a //= 2), :(a .= x .+ 1) => true, :(a .+= x) => true,
            :(out[1] += x) => true, :(c.x *= 2) => true)
        expr, expected = ex isa Pair ? ex : (ex, false)
        @test ok(expr) == expected
    end
    @test !ok(:(for i in 1:3; a += i; end))
    @test MTKB._chunk_is_update_head(:+=) && !MTKB._chunk_is_update_head(:(=)) &&
        !MTKB._chunk_is_update_head(:.+=) && !MTKB._chunk_is_update_head(:(==))

    statements(def) = :(function (out, x, p)
        a = sin(x)
        $def
        c = cos(b) + a
        d = c * p + b
        out[1] = d
        out
    end)
    types = Dict{Symbol, Any}(:a => Real, :b => Real, :c => Real, :d => Real)
    for def in (:((b, e) = (a * p, a)), :(function b(); 1.0; end), :(local b, e),
            :(begin b = a * p; b += a end), :(begin b = a * p; b *= 2 end))
        fn = statements(def)
        @test MTKB._shared_chunk_expr(fn, types, 1, Float64, false, false) === fn
        @test_throws ArgumentError MTKB._shared_chunk_expr(fn, types, 1, Float64, false, true)
    end
    # The same function with a plain definition is partitioned.
    @test MTKB._is_shared_chunk_expr(MTKB._shared_chunk_expr(statements(:(b = a * p)), types, 1, Float64, false, true))
end

@testset "helpers keep their noinline annotation under inbounds" begin
    fn = :(function (out, x, p)
        a = sin(x)
        b = a * p
        c = cos(b) + a
        out[1] = c
        out
    end)
    types = Dict{Symbol, Any}(:a => Real, :b => Real, :c => Real)
    for suppress_bounds in (false, true)
        ex = MTKB._shared_chunk_expr(fn, types, 1, Float64, suppress_bounds, true)
        helpers = [x.args[1] for x in ex.args[2].args[2].args
            if Meta.isexpr(x, :call) && Meta.isexpr(x.args[1], :function)]
        @test length(helpers) > 1
        # The annotation is the first statement of each helper's body, outside `@inbounds`.
        @test all(h -> h.args[2].args[1] == Expr(:meta, :noinline), helpers)
        @test all(h -> Meta.isexpr(h.args[2].args[2], :macrocall) == suppress_bounds, helpers)
    end
end

using InteractiveUtils: code_llvm
chunk_read_checked(s) = MTKB._read_chunk(s, 2)
chunk_read_unchecked(s) = @inbounds MTKB._read_chunk(s, 2)
chunk_write_checked(s) = MTKB._write_chunk!(s, 2, 1.0)
chunk_write_unchecked(s) = @inbounds MTKB._write_chunk!(s, 2, 1.0)

@testset "slot reads and writes take the caller's inbounds" begin
    data = MTKB._make_chunk_scratch(Float64, 15, 4, 0, 0, 0, Tuple{})
    s = MTKB.SharedChunkScratch{Nothing, typeof(data)}(data)
    llvm(f) = sprint(io -> code_llvm(io, f, Tuple{typeof(s)}; debuginfo = :none))
    @test occursin("throw_boundserror", llvm(chunk_read_checked))
    @test occursin("throw_boundserror", llvm(chunk_write_checked))
    # `--check-bounds=yes` (as under `Pkg.test`) ignores `@inbounds`.
    if Base.JLOptions().check_bounds == 0
        @test !occursin("throw_boundserror", llvm(chunk_read_unchecked))
        @test !occursin("throw_boundserror", llvm(chunk_write_unchecked))
    else
        script = """
        using ModelingToolkitBase, InteractiveUtils, Test
        const M = ModelingToolkitBase
        read_slot(s) = @inbounds M._read_chunk(s, 2)
        write_slot(s) = @inbounds M._write_chunk!(s, 2, 1.0)
        data = M._make_chunk_scratch(Float64, 15, 4, 0, 0, 0, Tuple{})
        s = M.SharedChunkScratch{Nothing, typeof(data)}(data)
        for f in (read_slot, write_slot)
            ir = sprint(io -> code_llvm(io, f, Tuple{typeof(s)}; debuginfo = :none))
            @test !occursin("throw_boundserror", ir)
        end
        """
        @test success(
            `$(Base.julia_cmd()) --startup-file=no --check-bounds=auto --project=$(dirname(Base.active_project())) -e $script`,
        )
    end
    @test_throws BoundsError MTKB._read_chunk(s, 5)
    @test_throws BoundsError MTKB._write_chunk!(s, 5, 1.0)
end

@testset "an invocation without duals leaves the dual flags" begin
    data = MTKB._make_chunk_scratch(Float64, 15, 2, 0, 0, 0, Tuple{})
    D = ForwardDiff.Dual{Nothing, Float64, 1}
    dual = MTKB.SharedChunkScratch{D, typeof(data)}(data)
    plain = MTKB.SharedChunkScratch{Nothing, typeof(data)}(data)
    MTKB._write_chunk!(dual, 1, D(1.0, ForwardDiff.Partials((2.0,))))
    @test data.dual[1]
    # A plain invocation reads only base values; it does not clear the flag.
    MTKB._write_chunk!(plain, 1, 3.0)
    @test data.dual[1] && MTKB._read_chunk(plain, 1) === 3.0
    # An invocation with duals writes each slot before it reads it, and sets the flag.
    MTKB._write_chunk!(dual, 1, 4.0)
    @test !data.dual[1] && MTKB._read_chunk(dual, 1) === 4.0
    MTKB._write_chunk!(dual, 1, D(5.0, ForwardDiff.Partials((6.0,))))
    @test MTKB._read_chunk(dual, 1) === D(5.0, ForwardDiff.Partials((6.0,)))
    MTKB._write_chunk!(plain, 2, 1)
    @test MTKB._read_chunk(plain, 2) === 1.0 && !data.dual[2]
end
