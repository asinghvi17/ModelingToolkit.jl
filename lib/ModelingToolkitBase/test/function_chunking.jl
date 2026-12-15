using ModelingToolkitBase, ForwardDiff, Test
using OrdinaryDiffEqRosenbrock, OrdinaryDiffEqNonlinearSolve
using StaticArrays: SVector
import SciMLBase
using ModelingToolkitBase: t_nounits as t, D_nounits as D
import ModelingToolkitBase as MTKB

struct OuterChunkTag end
struct InnerChunkTag end
# All values and partials of a (possibly nested) dual number, for exact comparison.
dual_parts(x::ForwardDiff.Dual) =
    [dual_parts(ForwardDiff.value(x)); reduce(vcat, map(dual_parts, ForwardDiff.partials(x).values); init = Float64[])]
dual_parts(x::Real) = [Float64(x)]

# A ring of coupled equations: neighbouring outputs share a little work, distant ones none.
function ring_system(n; name = :ring)
    @variables x(t)[1:n]
    @parameters k
    eqs = [
        D(x[i]) ~ k * (x[mod1(i + 1, n)] - 2x[i] + x[mod1(i - 1, n)])^2 / (1 + x[i]^2)
            for i in 1:n
    ]
    return mtkcompile(System(eqs, t; name))
end

function build_rhs(sys, rhss; kwargs...)
    p = MTKB.reorder_parameters(sys)
    args = collect(Any, (MTKB.flat_unknowns(sys), p..., t))
    opts = MTKB.BuildFunctionWrapperOptions(;
        p_start = 2, u_arg = 1, n_param_buffers = length(p), kwargs...
    )
    return MTKB.build_function_wrapper(sys, rhss, args, opts)
end

run_expr(ex, args...) = Base.invokelatest(eval(ex), args...)

# Count nested helper functions independently of the stateful callable constructor.
is_helper_call(a) = Meta.isexpr(a, :call) && Meta.isexpr(a.args[1], :function)
count_helpers(ex) = ex isa Expr ? Int(is_helper_call(ex)) + sum(count_helpers, ex.args; init=0) : 0
expect_chunked(ex) = count_helpers(ex) > 1

n = 200
sys = ring_system(n)
rhss = [eq.rhs for eq in equations(sys)]
p = MTKB.MTKParameters(sys, [only(parameters(sys)) => 0.7])
u = rand(n)
reference = zeros(n)
run_expr(build_rhs(sys, rhss; chunk_size = 0)[2], reference, u, p, 0.0)

@testset "explicit chunk_size splits the in-place function and matches" begin
    oop, iip = build_rhs(sys, rhss; chunk_size = 300)
    @test expect_chunked(iip)
    @test count_helpers(oop) == 0
    du = zeros(n)
    run_expr(iip, du, u, p, 0.0)
    @test du == reference
    @test run_expr(oop, u, p, 0.0) == reference
end

@testset "automatic mode leaves small functions alone" begin
    oop, iip = build_rhs(sys, rhss; chunk_size = -1)
    @test count_helpers(iip) == 0
    @test oop == build_rhs(sys, rhss; chunk_size = 0)[1]
    @test count_helpers(oop) == 0
end

@testset "chunking is off by default and with chunk_size = 0" begin
    @test MTKB.BuildFunctionWrapperOptions().chunk_size == 0
    @test count_helpers(build_rhs(sys, rhss)[2]) == 0
    @test count_helpers(build_rhs(sys, rhss; chunk_size = 0)[2]) == 0
    @test count_helpers(build_rhs(sys, rhss; chunk_size = 1)[2]) > 0
end

@testset "functions that cannot be split independently are left whole" begin
    @test count_helpers(build_rhs(sys, rhss; chunk_size = 300, create_bindings = true)[2]) == 0
    @test count_helpers(build_rhs(sys, rhss; chunk_size = 300, extra_assignments = [MTKB.Assignment(:unused, 1)])[2]) == 0
    @test count_helpers(build_rhs(sys, rhss; chunk_size = 300, output_type = Tuple)[2]) == 0
    # scalar (non-vector) results
    @test count_helpers(build_rhs(sys, first(rhss); chunk_size = 1)[2]) == 0
end

@testset "require_chunking keeps a function that fits one chunk whole" begin
    # The IR size that selects chunking exceeds chunk_size before the chunker drops aliases and
    # literal bindings, so for some sizes the remaining statements fit one chunk.
    small = ring_system(4; name = :small_ring)
    small_rhss = [eq.rhs for eq in equations(small)]
    small_p = MTKB.MTKParameters(small, [only(parameters(small)) => 0.7])
    small_u = [0.1, -0.2, 0.3, 0.4]
    expected = zeros(4)
    run_expr(build_rhs(small, small_rhss; chunk_size = 0)[2], expected, small_u, small_p, 0.0)
    whole = 0
    for c in 1:80
        oop, iip = build_rhs(small, small_rhss; chunk_size = c, require_chunking = true, output_type = Array)
        whole += !MTKB._is_shared_chunk_expr(iip)
        du = zeros(4)
        run_expr(iip, du, small_u, small_p, 0.0)
        @test du == expected
        @test run_expr(oop, small_u, small_p, 0.0) == expected
    end
    @test whole > 0
    # Strictness still applies to what cannot be bounded.
    statements = :(function (out, x)
        var"##cse#1" = [x]
        var"##cse#2" = sin(x)
        var"##cse#3" = var"##cse#2" + x
        out[1] = var"##cse#1"[1] + var"##cse#3"
        out
    end)
    @test_throws ArgumentError MTKB._shared_chunk_expr(statements,
        Dict{Symbol, Any}(Symbol("##cse#2") => Real, Symbol("##cse#3") => Real), 1, Float64, false, true)
end

@testset "small shared expressions split without duplicated dependency cones" begin
    # every output reads the same large subexpression, so the helpers would each redo it
    @variables y(t)[1:20]
    @parameters kk
    shared = sum(y[i]^2 * sin(y[i] + kk) for i in 1:20)
    eqs = [D(y[i]) ~ shared * y[i] for i in 1:20]
    sys2 = mtkcompile(System(eqs, t; name = :shared))
    rhss2 = [eq.rhs for eq in equations(sys2)]
    @test expect_chunked(build_rhs(sys2, rhss2; chunk_size = 20)[2])
    @test !expect_chunked(build_rhs(sys2, rhss2; chunk_size = -1)[2])
    # the automatic slice chunker declines this function
    ir = MTKB.SU.subset_ir(MTKB.get_irstructure(sys2), rhss2)
    @test MTKB._chunk_ranges(ir, rhss2, -1) === nothing
end

@testset "automatic slices are the statements reachable from each slice" begin
    full_ir = MTKB.get_irstructure(sys)
    reachable(r) = length(MTKB.SU.subset_ir(full_ir, rhss[r]))
    total = reachable(1:n)
    for target in (150, 300, 1000)
        ranges = MTKB._chunk_ranges(full_ir, rhss, target)
        @test ranges !== nothing
        @test reduce(vcat, collect.(ranges)) == 1:n
        # a slice is closed as soon as it reaches the target, and not before
        @test all(r -> reachable(r) >= target, ranges[1:(end - 1)])
        @test all(r -> reachable(first(r):(last(r) - 1)) < target, ranges[1:(end - 1)])
    end
    # the unrelated statements of a shared IR do not affect the sizes
    subset_ir = MTKB.SU.subset_ir(full_ir, rhss)
    @test MTKB._chunk_ranges(subset_ir, rhss, 300) == MTKB._chunk_ranges(full_ir, rhss, 300)
    @test MTKB._chunk_ranges(full_ir, rhss, total) === nothing
    @test MTKB._chunk_ranges(full_ir, rhss, 0) === nothing
end

@testset "automatic mode splits a large ODE right-hand side" begin
    nbig = 3000
    bigsys = ring_system(nbig; name = :bigring)
    ubig = rand(nbig)
    pbig = MTKB.MTKParameters(bigsys, [only(parameters(bigsys)) => 0.7])
    big_rhss = [eq.rhs for eq in equations(bigsys)]
    # Populate the public builder's IR before inspecting it; mtkcompile need not
    # have generated this RHS yet.
    reference_pair = build_rhs(bigsys, big_rhss)
    ir = MTKB.SU.subset_ir(MTKB.get_irstructure(bigsys), big_rhss)
    @test length(ir) > MTKB.DEFAULT_CHUNK_THRESHOLD
    # generic build_function_wrapper callers are not chunked by default
    @test count_helpers(reference_pair[2]) == 0
    expr_oop, expr_iip = MTKB.generate_rhs(bigsys, MTKB.GeneratedFunctionOptions(; expression = Val{true}))
    @test expect_chunked(expr_iip)
    expected = zeros(nbig)
    run_expr(reference_pair[2], expected, ubig, pbig, 0.0)
    du = zeros(nbig)
    run_expr(expr_iip, du, ubig, pbig, 0.0)
    @test du == expected
    prob = ODEProblem(bigsys, [bigsys.x => ubig, only(parameters(bigsys)) => 0.7], (0.0, 1.0))
    du_prob = zeros(nbig)
    prob.f(du_prob, ubig, prob.p, 0.0)
    @test du_prob == expected

    # The default is the stateless slice chunker: ordinary generated helpers, no evaluator
    # with scratch, so it works for any argument types and is safe to share.
    @test !MTKB._is_shared_chunk_expr(expr_iip)
    @test !MTKB._is_shared_chunk_expr(expr_oop)
    gfw_opts = MTKB.GeneratedFunctionOptions(; expression = Val{false}, wrap_gfw = Val{true})
    fdefault = MTKB.generate_rhs(bigsys, gfw_opts)
    @test !(fdefault.f_iip isa MTKB.SharedChunkFunction)
    @test !(fdefault.f_oop isa MTKB.SharedChunkFunction)
    funchunked = MTKB.generate_rhs(bigsys, gfw_opts; chunk_size = 0)
    u32 = Float32.(ubig)
    du32, ref32 = zeros(Float32, nbig), zeros(Float32, nbig)
    fdefault(du32, u32, pbig, 0.0f0)
    funchunked(ref32, u32, pbig, 0.0f0)
    @test du32 == ref32
    @test fdefault(u32, pbig, 0.0f0) == funchunked(u32, pbig, 0.0f0)
    nested = [
        ForwardDiff.Dual{OuterChunkTag}(
                ForwardDiff.Dual{InnerChunkTag}(x, 1.0), ForwardDiff.Dual{InnerChunkTag}(0.5, 0.0)
            ) for x in ubig
    ]
    du_nested, ref_nested = similar(nested), similar(nested)
    fdefault(du_nested, nested, pbig, 0.0)
    funchunked(ref_nested, nested, pbig, 0.0)
    @test dual_parts.(du_nested) == dual_parts.(ref_nested)
end

@testset "explicit chunking options reach the SciML function builders" begin
    rsys = ring_system(40; name = :optring)
    ru = rand(40)
    rp = MTKB.MTKParameters(rsys, [only(parameters(rsys)) => 0.7])
    fdefault = ODEFunction(rsys; jac = true)
    @test !(fdefault.f.f_iip isa MTKB.SharedChunkFunction)
    expected = zeros(40)
    fdefault(expected, ru, rp, 0.0)
    Jexpected = zeros(40, 40)
    fdefault.jac(Jexpected, ru, rp, 0.0)

    # an explicit `chunk_size` selects the shared-temporary chunker for the right-hand side and
    # the (dense matrix) Jacobian; the out-of-place variant, of inferred container, stays whole
    f = ODEFunction(rsys; jac = true, chunk_size = 50)
    @test f.f.f_iip isa MTKB.SharedChunkFunction
    @test !(f.f.f_oop isa MTKB.SharedChunkFunction)
    @test f.jac.f_iip isa MTKB.SharedChunkFunction
    du = zeros(40)
    f(du, ru, rp, 0.0)
    @test du == expected
    J = zeros(40, 40)
    f.jac(J, ru, rp, 0.0)
    @test J == Jexpected
    @test f.jac(ru, rp, 0.0) == Jexpected

    # `require_chunking` guarantees the in-place variant; with an inferred container the
    # out-of-place variant stays whole, without error
    finf = ODEFunction(rsys; chunk_size = 50, require_chunking = true)
    @test finf.f.f_iip isa MTKB.SharedChunkFunction
    @test !(finf.f.f_oop isa MTKB.SharedChunkFunction)
    @test finf.f(ru, rp, 0.0) == expected
    freq = ODEFunction(rsys; chunk_size = 50, require_chunking = true, similarto = Array)
    @test freq.f.f_iip isa MTKB.SharedChunkFunction
    @test freq.f.f_oop isa MTKB.SharedChunkFunction
    @test freq.f(ru, rp, 0.0) == expected

    # observed functions are built with the same options
    @test freq.observed.chunk_size == 50 && freq.observed.require_chunking
    fobs = ODEFunction(rsys; chunk_size = 1, similarto = Array)
    xs = collect(unknowns(rsys))
    obsfn = fobs.observed(xs)
    @test obsfn.f_oop isa MTKB.SharedChunkFunction
    @test obsfn(ru, rp, 0.0) == ru
    @test deepcopy(fobs.observed).chunk_size == 1

    # the options travel with the problem keywords to the initialization problem
    @variables xd(t)[1:6] yd(t)[1:6]
    @parameters kd
    deqs = [
        [D(xd[i]) ~ kd * yd[i] - xd[i] for i in 1:6];
        [0 ~ yd[i]^3 + yd[i] - sin(xd[i]) - xd[mod1(i + 1, 6)] for i in 1:6]
    ]
    dsys = mtkcompile(System(deqs, t; name = :initchunks))
    op = [collect(xd) .=> 0.1; kd => 0.5]
    guesses = collect(yd) .=> 0.2
    prob0 = ODEProblem{true, MTKB.SciMLBase.FullSpecialize}(dsys, op, (0.0, 1.0); guesses)
    prob1 = ODEProblem{true, MTKB.SciMLBase.FullSpecialize}(dsys, op, (0.0, 1.0); guesses, chunk_size = 1)
    init0 = prob0.f.initialization_data.initializeprob
    init1 = prob1.f.initialization_data.initializeprob
    @test !(init0.f.f.f_iip isa MTKB.SharedChunkFunction)
    @test init1.f.f.f_iip isa MTKB.SharedChunkFunction
    r0, r1 = zeros(length(init0.u0)), zeros(length(init1.u0))
    init0.f(r0, init0.u0, init0.p)
    init1.f(r1, init1.u0, init1.p)
    @test r0 == r1

    # invalid chunking options are reported where the options are made
    @test_throws ArgumentError MTKB.GeneratedFunctionOptions(; chunk_eltype = Int)
    @test_throws ArgumentError MTKB.GeneratedFunctionOptions(; chunk_eltype = BigFloat)
    @test_throws ArgumentError MTKB.GeneratedFunctionOptions(; chunk_size = 0, require_chunking = true)
    @test_throws ArgumentError MTKB.BuildFunctionWrapperOptions(; chunk_size = 1, chunk_eltype = Float64 => 1)
    @test_throws ArgumentError ODEFunction(rsys; chunk_size = 50, chunk_eltype = Int)

    # the positional constructors without the chunking fields still work, with chunking unset
    base = MTKB.GeneratedFunctionOptions(; expression = Val{false})
    compat = typeof(base)(base.eval_expression, base.eval_module, base.compiler_options, base.codegen)
    @test compat.chunk_size === nothing && compat.chunk_eltype === Float64 && !compat.require_chunking
    @test MTKB.chunk_kwargs(compat) == (; chunk_size = 0, chunk_eltype = Float64, require_chunking = false)
    @test MTKB.chunk_kwargs(compat, -1).chunk_size == -1
    ofc = MTKB.ObservedFunctionCache(rsys, Dict(), false, false, @__MODULE__, true, true)
    @test ofc.chunk_size === nothing && !ofc.require_chunking
end

@testset "require_chunking throws only for a large in-place function it cannot split" begin
    shared(res) = any(x -> x isa Expr && MTKB._is_shared_chunk_expr(x), res)
    # a function below the threshold stays whole
    @test count_helpers(build_rhs(sys, rhss; chunk_size = 10^6, require_chunking = true)[2]) == 0
    # helpers that cannot be in-place array functions stay whole without error, above the
    # threshold too: a scalar output, a tuple or `SVector` container, an out-of-place-only build
    @test !shared(build_rhs(sys, first(rhss); chunk_size = 1, require_chunking = true))
    @test !shared(build_rhs(sys, rhss; chunk_size = 1, require_chunking = true, output_type = Tuple))
    @test !shared(build_rhs(sys, rhss; chunk_size = 1, require_chunking = true, output_type = SVector))
    oop_only = MTKB.Symbolics.CodegenFunctionOptions(; iip_config = (true, false))
    @test !shared(build_rhs(sys, rhss; chunk_size = 1, require_chunking = true,
        codegen_function_options = oop_only))
    # the same options do not chunk them when chunking is merely requested
    @test !shared(build_rhs(sys, rhss; chunk_size = 1, output_type = SVector))
    # an in-place array function above the threshold that cannot be partitioned is an error
    # rather than a silent fallback
    wrapped = MTKB.Symbolics.CodegenFunctionOptions(; wrap_code = (identity, ex -> ex))
    @test_throws "require_chunking: an in-place function above the chunking threshold" build_rhs(
        sys, rhss; chunk_size = 1, require_chunking = true, codegen_function_options = wrapped)
    @test !shared(build_rhs(sys, rhss; chunk_size = 1, codegen_function_options = wrapped))
    # the threshold counts the statements of extra assignments too, which can carry all of an
    # in-place function's work (an output written with `SetArray`, `expr === nothing`)
    Code = MTKB.SU.Code
    ir = MTKB.get_irstructure(sys)
    setter = [Code.Assignment(:tmp, Code.SetArray(false, :out, rhss))]
    @test MTKB._chunk_ir_size(ir, nothing, setter) == MTKB._chunk_ir_size(ir, rhss) > 0
    @test MTKB._chunk_ir_size(ir, nothing) == 0
    @test_throws "require_chunking: an in-place function above the chunking threshold" build_rhs(
        sys, nothing; chunk_size = 1, require_chunking = true, extra_assignments = setter)
    # an unsupported definition form, under `require_chunking` only
    fn = :(function (out, x)
        (a, b) = (sin(x), cos(x))
        local var"##cse#1" = a + x
        local var"##cse#2" = var"##cse#1" * b
        out[1] = var"##cse#2" + a
        out
    end)
    types = Dict{Symbol, Any}(Symbol("##cse#1") => Real, Symbol("##cse#2") => Real)
    @test MTKB._shared_chunk_expr(fn, types, 1, Float64, false, false) === fn
    @test_throws ArgumentError MTKB._shared_chunk_expr(fn, types, 1, Float64, false, true)
end

@testset "aliased output still works without chunking; chunked with separate buffers is bitwise equal" begin
    @variables y(t)[1:4]
    ring = mtkcompile(System([D(y[i]) ~ y[mod1(i + 1, 4)]^2 for i in 1:4], t; name = :small))
    ring_rhss = [eq.rhs for eq in equations(ring)]
    ring_p = MTKB.MTKParameters(ring, [])
    input = [1.0, 2.0, 3.0, 4.0]
    # Compilation may permute unknowns/equations. Compare snapshot aliasing with
    # the same compiled system's separate-buffer evaluation, not a presumed order.
    expected_ring = zeros(4)
    run_expr(build_rhs(ring, ring_rhss; chunk_size=0)[2], expected_ring,
        copy(input), ring_p, 0.0)
    for kwargs in ((;), (; chunk_size = 0))
        iip = build_rhs(ring, ring_rhss; kwargs...)[2]
        buffer = copy(input)
        @test run_expr(iip, buffer, buffer, ring_p, 0.0) === buffer
        @test buffer == expected_ring
    end
    chunked = build_rhs(ring, ring_rhss; chunk_size = 1)[2]
    @test expect_chunked(chunked)
    out = zeros(4)
    @test run_expr(chunked, out, input, ring_p, 0.0) === out
    @test out == expected_ring
end

@testset "statement partitions retain opaque lifetimes" begin
    statements = Any[:(a = [x]), :(b = sin(x)), :(c = b + x), :(out[1] = a[1] + c), :out]
    plan = MTKB._shared_chunk_plan(statements, Dict(:b=>Real, :c=>Real), 1)
    @test first(plan.ranges) == 1:4
    @test reduce(vcat, collect.(plan.ranges)) == eachindex(statements)
end

@testset "array values of a non-Array type cross chunks as constructions or dense copies" begin
    # e.g. a rule that builds `[a, b]` as a static vector: the node's symtype is still a
    # `Vector`, but no dense Array slot can hold the value
    struct TinyVec{N, E} <: AbstractVector{E}
        data::NTuple{N, E}
    end
    TinyVec{N}(xs...) where {N} = TinyVec{N, promote_type(map(typeof, xs)...)}(promote(xs...))
    Base.size(::TinyVec{N}) where {N} = (N,)
    Base.getindex(v::TinyVec, i::Int) = v.data[i]
    @variables a b
    SU = MTKB.SymbolicUtils
    T = MTKB.Symbolics.VartypeT
    literal = SU.Term{T}(SU.array_literal, Any[Vector, a, b]; type = Vector{Real}, shape = [1:2])
    built = SU.Term{T}(TinyVec{2}, Any[a, b]; type = Vector{Real}, shape = [1:2])
    @test MTKB._chunk_binding_type(literal) == Vector{Real}
    @test MTKB._chunk_binding_type(built) == TinyVec{2}
    @test MTKB._chunk_binding_type(SU.unwrap(a)) == Real
    statements = Any[:(v = f(x)), :(y = sin(x)), :(z = y + x), :(out[1] = v[1] + z), :out]
    for (V, range) in ((Vector{Real}, 1:1), (TinyVec{2}, 1:4))
        plan = MTKB._shared_chunk_plan(statements, Dict(:v => V, :y => Real, :z => Real), 1)
        @test first(plan.ranges) == range
        @test !haskey(plan.slots, :v) || first(plan.slots[:v]) === :array
    end
    # A computed isbits array value in a dense array slot is stored as a dense copy.
    data = (real=zeros(0), partials=zeros(15, 0), dual=Bool[], int=Int[], bool=Bool[],
        arrays=Vector{Any}(undef, 2), objects=())
    scratch = MTKB.SharedChunkScratch{Nothing, typeof(data)}(data)
    MTKB._write_chunk_array!(scratch, 1, TinyVec{2}(1.0, 2.0), Vector{Real})
    MTKB._write_chunk_array!(scratch, 2, TinyVec{2}(1, 2), Vector{Int})
    @test MTKB._read_chunk_array(scratch, 1, Vector{Real}) == [1.0, 2.0]
    @test MTKB._read_chunk_array(scratch, 2, Vector{Int}) == [1, 2]
    @test_throws ArgumentError MTKB._write_chunk_array!(scratch, 1, view(zeros(2), :), Vector{Real})
    # an isbits array that points to memory is not copied
    struct PtrVec <: AbstractVector{Float64}
        p::Ptr{Float64}
    end
    Base.size(::PtrVec) = (1,)
    Base.getindex(v::PtrVec, i::Int) = unsafe_load(v.p, i)
    @test_throws ArgumentError MTKB._write_chunk_array!(scratch, 1, PtrVec(C_NULL), Vector{Real})
    # the check is a constant of the compiled code, not a recursive call per write
    for (V, isvalue) in ((TinyVec{2, Float64}, true), (PtrVec, false), (Vector{Float64}, false))
        typed = only(Base.code_typed(MTKB._chunk_isbits_value, (V,)))
        @test typed.first.code[end] == Core.ReturnNode(isvalue)
    end
    # under AD, a dual value is copied with the invocation's dual element type
    FD = MTKB.ForwardDiff
    Dl = FD.Dual{Nothing, Float64, 1}
    dual_scratch = MTKB.SharedChunkScratch{Dl, typeof(data)}(data)
    duals = TinyVec{2}(FD.Dual{Nothing}(1.0, 1.0), FD.Dual{Nothing}(2.0, 0.0))
    MTKB._write_chunk_array!(dual_scratch, 1, duals, Vector{Real})
    @test MTKB._read_chunk_array(dual_scratch, 1, Vector{Real}) isa Vector{Dl}
    @test MTKB._read_chunk_array(dual_scratch, 1, Vector{Real}) == [duals[1], duals[2]]
    MTKB._write_chunk_array!(dual_scratch, 2, TinyVec{2}(1.0, 2.0), Vector{Real})
    @test MTKB._read_chunk_array(dual_scratch, 2, Vector{Real}) isa Vector{Float64}
    # A strictly chunked function constructs such a value again where it is used, so the
    # chunks stay bounded and only the scalar operands cross between them. A value computed
    # from it crosses as a dense copy.
    twice(v::TinyVec{2}) = TinyVec{2}(2v[1], 2v[2])
    # a value wrapper of array storage: each construction would own separate storage
    struct WrapVec{V <: AbstractVector{Float64}} <: AbstractVector{Float64}
        v::V
    end
    counts = Dict(:c1 => 1, :c2 => 2, :w => 1)
    scalars = Dict{Symbol, Any}(:c1 => Real, :c2 => Real, :w => Vector{Real})
    @test MTKB._chunk_immutable_constructor_call(:($(TinyVec{2})(c1, 3)), counts, scalars)
    @test !MTKB._chunk_immutable_constructor_call(:($(TinyVec{2})(c2, 3)), counts, scalars)
    @test !MTKB._chunk_immutable_constructor_call(:($(TinyVec{2})(f(c1), 3)), counts, scalars)
    @test !MTKB._chunk_immutable_constructor_call(:($(TinyVec{2})(w, 3)), counts, scalars)
    @test !MTKB._chunk_immutable_constructor_call(:($(TinyVec{2})(c3, 3)), counts, scalars)
    @test !MTKB._chunk_immutable_constructor_call(:($(Vector{Float64})(undef, 2)), counts, scalars)
    @test !MTKB._chunk_immutable_constructor_call(:($(WrapVec)(c1)), counts, scalars)
    @test !MTKB._chunk_immutable_constructor_call(:($(AbstractVector{Float64})(c1)), counts, scalars)
    fn = :(function (out, x)
        local var"##cse#1" = x[1] * 2
        local var"##cse#2" = $(TinyVec{2})(var"##cse#1", 3)
        local var"##cse#3" = sin(x[2])
        local var"##cse#4" = var"##cse#3" + 1
        local var"##cse#6" = $twice(var"##cse#2")
        local var"##cse#5" = var"##cse#4" * var"##cse#3"
        out[1] = var"##cse#2"[1] + var"##cse#2"[2] * var"##cse#5" + var"##cse#6"[2]
        out
    end)
    types = Dict{Symbol, Any}(Symbol("##cse#", i) => Real for i in (1, 3, 4, 5))
    types[Symbol("##cse#2")] = TinyVec{2}
    types[Symbol("##cse#6")] = Vector{Real}
    chunked = MTKB._shared_chunk_expr(fn, types, 1, Float64, false, true)
    @test count_helpers(chunked) > 2
    @test !occursin("##cse#2", string(chunked))
    @test occursin("_write_chunk_array!", string(chunked))
    x = [0.3, 0.7]
    f = eval(chunked)
    @test Base.invokelatest(f, zeros(1), x) == run_expr(fn, zeros(1), x)
end

@testset "non-Array output types are not chunked" begin
    # a minimal labelled-vector type whose `vcat` would not reproduce the requested output
    struct LabelledVec <: AbstractVector{Float64}
        data::Vector{Float64}
        labels::Vector{Symbol}
    end
    Base.size(v::LabelledVec) = size(v.data)
    Base.getindex(v::LabelledVec, i::Int) = v.data[i]
    Base.setindex!(v::LabelledVec, x, i::Int) = (v.data[i] = x)
    Base.similar(v::LabelledVec, ::Type{Float64}, dims::Dims{1}) =
        LabelledVec(zeros(dims), v.labels[1:min(end, dims[1])])
    for output_type in (LabelledVec, Vector{Float64}, Array)
        kwargs = (; chunk_size = 1, output_type)
        expected = output_type === LabelledVec ? 0 : 1
        @test (count_helpers(build_rhs(sys, rhss; kwargs...)[2]) > 0) == (expected > 0)
    end
    @test build_rhs(sys, rhss; chunk_size = 1, output_type = LabelledVec) ==
        build_rhs(sys, rhss; chunk_size = 0, output_type = LabelledVec)
end

@testset "unspecified output type keeps the runtime container of the out-of-place function" begin
    # `similar` keeps the wrapper, `vcat` of wrappers does not
    struct LabelledU <: AbstractVector{Float64}
        data::Vector{Float64}
    end
    Base.size(v::LabelledU) = size(v.data)
    Base.getindex(v::LabelledU, i::Int) = v.data[i]
    Base.setindex!(v::LabelledU, x, i::Int) = (v.data[i] = x)
    Base.similar(::LabelledU, ::Type{Float64}, dims::Dims{1}) = LabelledU(zeros(dims))
    MTKB.SU.Code.create_array(::Type{LabelledU}, ::Nothing, ::Val{1}, ::Val, vals...) =
        LabelledU(collect(Float64, vals))
    Base.vcat(a::LabelledU, rest::LabelledU...) = vcat(a.data, (r.data for r in rest)...)

    oop, iip = build_rhs(sys, rhss; chunk_size = 1)
    oop0, iip0 = build_rhs(sys, rhss; chunk_size = 0)
    @test count_helpers(iip) > 1
    @test count_helpers(oop) == 0
    @test oop == oop0
    lu = LabelledU(u)
    result = run_expr(oop, lu, p, 0.0)
    @test result isa LabelledU
    @test typeof(result) === typeof(run_expr(oop0, lu, p, 0.0))
    @test result == reference
    du = zeros(n)
    run_expr(iip, du, lu, p, 0.0)
    @test du == reference
    # an explicit plain Array type still chunks both variants
    @test count_helpers(build_rhs(sys, rhss; chunk_size = 1, output_type = Array)[1]) > 1
end

@testset "an ODEProblem under require_chunking builds, chunks what it can and solves" begin
    # A DAE whose right-hand side and initialization residual exceed the threshold. Its other
    # functions (out-of-place getters, `SVector` maps of `FullSpecialize`, observed scalars)
    # cannot be partitioned and stay whole without error.
    m = 12
    @variables xr(t)[1:m] yr(t)[1:m]
    @parameters kr
    eqs = [
        [D(xr[i]) ~ kr * yr[i] - xr[i] + sin(xr[mod1(i + 1, m)]) for i in 1:m];
        [0 ~ yr[i]^3 + yr[i] - sin(xr[i]) - cos(xr[mod1(i + 1, m)]) - yr[mod1(i + 2, m)] / 4 for i in 1:m]
    ]
    rsys = mtkcompile(System(eqs, t; name = :requiredae))
    op = [collect(xr) .=> 0.1; kr => 0.5]
    guesses = collect(yr) .=> 0.2
    inner(f) = hasproperty(f, :f_iip) ? f : inner(f.f)
    for spec in (SciMLBase.AutoSpecialize, SciMLBase.FullSpecialize)
        prob0 = ODEProblem{true, spec}(rsys, op, (0.0, 1.0); guesses)
        prob1 = ODEProblem{true, spec}(rsys, op, (0.0, 1.0); guesses, chunk_size = 5,
            require_chunking = true)
        @test inner(prob1.f.f).f_iip isa MTKB.SharedChunkFunction
        @test !(inner(prob0.f.f).f_iip isa MTKB.SharedChunkFunction)
        init1 = prob1.f.initialization_data.initializeprob
        @test inner(init1.f.f).f_iip isa MTKB.SharedChunkFunction
        sol0 = solve(prob0, Rodas5P())
        sol1 = solve(prob1, Rodas5P())
        @test SciMLBase.successful_retcode(sol1)
        @test sol1.u[end] == sol0.u[end]
        @test sol1[yr[1]] == sol0[yr[1]]
    end
end

@testset "keyword entry points take chunk_size = nothing" begin
    # `nothing` (what `SciMLFunctionOptions` passes when unset) keeps each generator's default
    f0 = MTKB.generate_rhs(sys; expression = Val{false})
    fn = MTKB.generate_rhs(sys; expression = Val{false}, chunk_size = nothing)
    u = collect(range(-0.5, 0.5; length = n))
    p = MTKB.MTKParameters(sys, [only(parameters(sys)) => 0.7])
    @test fn[1](u, p, 0.0) == f0[1](u, p, 0.0)
    @test !(MTKB.generate_jacobian(sys; expression = Val{false}, chunk_size = nothing)[2] isa
            MTKB.SharedChunkFunction)
    @test MTKB.generate_tgrad(sys; expression = Val{false}, chunk_size = nothing) isa Tuple
    obs = MTKB.build_explicit_observed_function(sys, unknowns(sys); chunk_size = nothing)
    @test obs(u, p, 0.0) == u
    # `require_chunking` alone uses the default threshold, which this function is below: whole
    req = MTKB.generate_rhs(sys; expression = Val{false}, chunk_size = nothing,
        require_chunking = true, similarto = Array)
    @test !(req[2] isa MTKB.SharedChunkFunction)
    @test req[1](u, p, 0.0) == f0[1](u, p, 0.0)
    # with a chunk size, the keyword entry point chunks
    req = MTKB.generate_rhs(sys; expression = Val{false}, chunk_size = 50,
        require_chunking = true, similarto = Array)
    @test req[2] isa MTKB.SharedChunkFunction
    @test req[1](u, p, 0.0) == f0[1](u, p, 0.0)
end
