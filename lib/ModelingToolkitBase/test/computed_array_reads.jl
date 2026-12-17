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
    @test isequal(computed(dot(k * P, Q)), k * P[1] * Q[1] + k * P[2] * Q[2] + k * P[3] * Q[3])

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
        z ~ (k * P)[1] * x,
        w ~ (M * P)[2],
        v ~ ifelse(x > 0, k * P, Q)[2],
        d ~ dot(k * P, Q),
        D(x) ~ -x + a[1] + y + z + w + v + d,
    ]
    @mtkcompile sys = System(eqs, t)
    prob = ODEProblem(sys, [], (0.0, 1.0))
    u, p = prob.u0, prob.p
    xv = u[1]
    expected = [xv * (2.0 - 0.1) / 2.0, 2.0 * 1.0 * xv, 2xv * 2.0, 2.0 * 2.0, 2.0 * (0.5 + 0.2 + 0.6)]
    obs = MTKB.build_explicit_observed_function(sys, [y, z, w, v, d])
    @test obs(u, p, 0.0) ≈ expected
    du = zeros(1)
    prob.f.f(du, u, p, 0.0)
    @test du[1] ≈ -xv + (1.0 - 0.5) / 2.0 + sum(expected)
    # No array is computed: the in-place right-hand side allocates nothing.
    f! = prob.f.f
    f!(du, u, p, 0.0)
    @test (@allocated f!(du, u, p, 0.0)) == 0
    code = string(MTKB.generate_rhs(sys; expression = Val{true})[2])
    @test !occursin("broadcast", code)
    @test !occursin("dot", code)
end
