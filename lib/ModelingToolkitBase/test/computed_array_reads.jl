using ModelingToolkitBase, Symbolics, Test
using ModelingToolkitBase: t_nounits as t, D_nounits as D
using LinearAlgebra: dot, normalize, norm
import ModelingToolkitBase as MTKB

# `getindex(A, i...)` of a symbolic array `A` as codegen sees it after substitution: a term,
# not the eager element some `getindex` methods build.
read(A, idxs...) = MTKB.maketerm(typeof(A), getindex, Any[A, idxs...], nothing)
computed(x) = MTKB._computed_read(Symbolics.unwrap(x))

@testset "computed elements of constant-index reads" begin
    @variables P[1:3] Q[1:3] s k x
    P, Q, s, k, x = Symbolics.unwrap.((P, Q, s, k, x))
    # Elementwise: a scalar multiple, a difference divided by a scalar, a broadcast.
    @test isequal(computed(read(k * P, 2)), k * P[2])
    @test isequal(computed(read((P - Q) / s, 3)), (P[3] - Q[3]) / s)
    @test isequal(computed(read(k * broadcast(-, P, Q), 1)), k * (P[1] - Q[1]))
    # Nested: the operands' elements are computed too.
    @test isequal(computed(read(k * ((P - Q) / s), 2)), k * ((P[2] - Q[2]) / s))
    # A choice between arrays by a scalar condition.
    @test isequal(computed(read(ifelse(x > 0, k * P, Q), 2)), ifelse(x > 0, k * P[2], Q[2]))
    # An array literal, and a matrix product (with a literal matrix).
    M = Symbolics.unwrap(Symbolics.wrap.([x 0 0; 0 2x 0; 0 0 1]))
    MP = M * P
    @test isequal(computed(read(MP, 2)), 2x * P[2])
    literal = MTKB.arguments(MP)[1]
    @test MTKB.operation(literal) === MTKB.SU.array_literal
    @test isequal(MTKB._computed_element(literal, (3, 3), [2, 2]), 2x)
    # A normalized vector: the element over the vector's norm.
    @test isequal(computed(read(normalize(k * P), 3)), k * P[3] / norm(k * P))
    # A dot product of real vectors, one of which has computed elements.
    @test computed(dot(k * P, Q)) === nothing

    # Not rewritten: reads of a plain array, a dot product of plain arrays (which allocates
    # nothing), a product of two arrays that is not a matrix product, a broadcast that extends a
    # singleton dimension, or a non-constant index.
    @test computed(read(P, 2)) === nothing
    @test computed(dot(P, Q)) === nothing
    @variables R[1:3, 1:1] S[1:1, 1:2] i::Int
    R, S, i = Symbolics.unwrap.((R, S, i))
    @test computed(read(broadcast(+, R, S), 1, 2)) === nothing
    @test computed(read(k * P, i)) === nothing
end

@testset "a system's functions read computed elements" begin
    @parameters P[1:3] = [1.0, 2.0, 3.0] Q[1:3] = [0.5, 0.1, 0.2] k = 2.0
    # A bound array parameter, substituted into its indexed uses.
    @parameters a[1:3] = (P - Q) / k
    @variables x(t) = 1.0 y(t) z(t) w(t) v(t) d(t)
    M = [x 0 0; 0 2x 0; 0 0 1]
    eqs = [
        y ~ x * a[2],
        z ~ (k*P)[1] * x,
        w ~ (M*P)[2],
        v ~ ifelse(x > 0, k * P, Q)[2],
        d ~ dot(k * P, Q),
        D(x) ~ -x + a[1] + y + z + w + v + d,
    ]
    @mtkcompile sys = System(eqs, t)
    prob = ODEProblem(sys, [], (0.0, 1.0))
    u, p = prob.u0, prob.p
    xv = u[1]
    expected = [
        xv * (2.0 - 0.1) / 2.0,
        2.0 * 1.0 * xv,
        2xv * 2.0,
        2.0 * 2.0,
        2.0 * (0.5 + 0.2 + 0.6),
    ]
    obs = MTKB.build_explicit_observed_function(sys, [y, z, w, v, d])
    @test obs(u, p, 0.0) ≈ expected
    du = zeros(1)
    prob.f.f(du, u, p, 0.0)
    @test du[1] ≈ -xv + (1.0 - 0.5) / 2.0 + sum(expected)
    # The dot product remains a runtime array operation.
    code = string(MTKB.generate_rhs(sys; expression = Val{true})[2])
    @test !occursin("broadcast", code)
    @test occursin("dot", code)
end

gsel(a::Float64) = 2a
branching_read(a) = a > 0 ? 2a : -a
registered_read(a) = 2a
@register_symbolic registered_read(a)
struct ReadCallable end
(::ReadCallable)(a::Float64) = 2a

@testset "conservative array reads" begin
    @variables P[1:3] Q[1:3] k A[1:60, 1:60] v[1:60]
    P, Q, k, A, v = Symbolics.unwrap.((P, Q, k, A, v))
    calls = Ref(0)
    effect = a -> (calls[] += 1; a)
    for f in (gsel, branching_read, registered_read, ReadCallable(), effect, a -> [a])
        B = broadcast(f, P)
        @test computed(read(B, 2)) === nothing
        # Nested reads must also avoid calling f while constructing scalar code.
        @test computed(read(k * B, 2)) === nothing
        @test computed(read(B + Q, 2)) === nothing
        @test computed(read(ifelse(k > 0, B, Q), 2)) === nothing
        @test computed(read(normalize(k * B), 2)) === nothing
    end
    @test calls[] == 0
    for f in (gsel, branching_read, ReadCallable())
        B = broadcast(f, P)
        for (ex, expected) in zip((k * B, B + Q, ifelse(k > 0, B, Q)), (8.0, 8.0, 4.0))
            scalar = something(computed(read(ex, 2)), read(ex, 2))
            fn = Symbolics.build_function(
                Symbolics.wrap(scalar),
                Symbolics.wrap(P),
                Symbolics.wrap(Q),
                Symbolics.wrap(k);
                expression = Val(false),
            )
            @test fn([1.0, 2.0, 3.0], [3.0, 4.0, 5.0], 2.0) == expected
        end
    end
    # The shared budget bounds total terms across separate reads.
    budget = Ref(256)
    results = [MTKB._computed_read(read(A * v, i), budget) for i = 1:60]
    @test count(!isnothing, results) == 4
    @test budget[] == 16
    @test computed(read(broadcast(+, P, Ref(2.0)), 2)) === nothing
    @test computed(read(broadcast(+, P, (1.0, 2.0, 3.0)), 2)) === nothing
    @variables O[0:2] E[1:0] B[1:2, 1:3] C[1:3, 1:2]
    O, E, B, C = Symbolics.unwrap.((O, E, B, C))
    @test computed(read(k * O, 1)) === nothing
    @test MTKB._array_element(k * E, [1]) === nothing
    @test isequal(computed(read(B * C, 2, 1)), sum(B[2, j] * C[j, 1] for j = 1:3))
    literal = Symbolics.unwrap(Symbolics.wrap.([k 2k 3k; 4k 5k 6k]))
    @test isequal(computed(read(literal * P, 2)), 4k * P[1] + 5k * P[2] + 6k * P[3])
    # Real declarations must not erase runtime conjugation in dot.
    @test computed(dot(k * P, Q)) === nothing
    sys = complete(System(Equation[]; name = :complex_read))
    code = MTKB.build_function_wrapper(
        sys,
        dot(k * P, Q),
        P,
        Q,
        k;
        u_arg = -1,
        p_start = 4,
        p_end = 3,
        wrap_mtkparameters = false,
    )
    fn = MTKB.eval_or_rgf(code isa Tuple ? code[1] : code)
    pv = [1 + 2im, 2 - im, 3 + im]
    qv = [2 - im, -1 + im, 1 + 3im]
    @test fn(pv, qv, 2.0) ≈ dot(2pv, qv)
end

@testset "shared scalar operands are visited once" begin
    @variables x P[1:3] Q[1:3] A[1:3, 1:3] v[1:3]
    x, P, Q, A, v = Symbolics.unwrap.((x, P, Q, A, v))
    y = x
    for i = 1:28
        y = y + sin(y)
    end
    seen = Base.IdSet{Any}()
    @test MTKB._safe_read_broadcasts(y * P, seen)
    @test length(seen) <= 100
    B = P
    for i = 1:28
        B = broadcast(-, B, broadcast(/, B, 2))
    end
    cache = IdDict{Any,Dict{Tuple,Any}}()
    @test MTKB._computed_element(B, (3,), [1], Ref(256), cache) !== nothing
    @test length(cache) <= 60
    calls = Ref(0)
    effect = a -> (calls[] += 1; a)
    scalar = read(broadcast(effect, P), 2)
    @test computed(read(scalar * Q, 1)) === nothing
    @test computed(read(scalar * (A * v), 1)) === nothing
    @test calls[] == 0
end

read_allocations(f, du, u, p) = (f(du, u, p, 0.0); @allocated f(du, u, p, 0.0))

@testset "computed reads allocate nothing without dot" begin
    @parameters P[1:3] = [1.0, 2.0, 3.0] k = 2.0
    @variables x(t) = 1.0
    @mtkcompile sys = System([D(x) ~ (k*P)[1] * x], t)
    prob = ODEProblem(sys, [], (0.0, 1.0))
    du = similar(prob.u0)
    @test read_allocations(prob.f.f, du, prob.u0, prob.p) == 0
end
