using ModelingToolkit, FMIImport, ForwardDiff, FiniteDiff, NonlinearSolve, SciMLBase, Test
using ModelingToolkit: t_nounits as t

@testset "FMU directional derivatives in a coupled nonlinear system" begin
    ext = Base.get_extension(ModelingToolkit, :MTKFMIExt)
    path = joinpath(@__DIR__, "fmus", "SimpleAdder.fmu")
    fmu = FMIImport.loadFMU(path; type = :ME)
    # SimpleAdder: dc = a + b + value, out = dc, out2 = 2c.
    wrapper = ext.FMI2InstanceWrapper(
        fmu, UInt32[1], UInt32[0], UInt32[4, 5], UInt32[6], UInt32[2, 3], 1.0e-6
    )
    try
        outputs(z) = copy(wrapper(z[1:1], z[2:3], [1.0], 0.0))
        z = [0.7, 0.2, 0.3]
        jac = ForwardDiff.jacobian(outputs, z)
        @test jac ≈ [0 1 1; 0 1 1; 2 0 0]
        @test jac ≈ FiniteDiff.finite_difference_jacobian(outputs, z, Val(:central)) atol = 1.0e-9
        @test_throws ArgumentError ForwardDiff.jacobian(
            p -> wrapper([0.7], [0.2, 0.3], p, 0.0), [1.0]
        )
        @test_throws ArgumentError ForwardDiff.derivative(
            time -> wrapper([0.7], [0.2, 0.3], [1.0], time)[1], 0.0
        )
    finally
        ext.reset_instance!(wrapper)
        FMIImport.unloadFMU(fmu)
    end

    fmus = [FMIImport.loadFMU(path; type = :ME) for _ in 1:2]
    @named left = ModelingToolkit.FMIComponent(Val(2); fmu = fmus[1], type = :ME)
    @named right = ModelingToolkit.FMIComponent(Val(2); fmu = fmus[2], type = :ME)
    @mtkcompile coupled = System(
        [
            left.a ~ -left.c^3 - 0.25right.c,
            left.b ~ 0.0,
            right.a ~ -right.c^3 + 0.25left.c,
            right.b ~ 0.0,
        ], t; systems = [left, right]
    )
    ode = ODEProblem(coupled, [left.c => 0.7, right.c => 0.8], (0.0, 1.0))
    # Solve the steady-state residual generated from the coupled MTK system.
    residual(u, p) = ode.f(u, p, 0.0)
    try
        jac = ForwardDiff.jacobian(u -> residual(u, ode.p), ode.u0)
        @test jac ≈ FiniteDiff.finite_difference_jacobian(
            u -> residual(u, ode.p), ode.u0, Val(:central)
        ) atol = 1.0e-9
        prob = NonlinearProblem(residual, ode.u0, ode.p)
        ad = solve(prob, NewtonRaphson(; autodiff = AutoForwardDiff()); abstol = 1.0e-11, reltol = 1.0e-11)
        fd = solve(prob, NewtonRaphson(; autodiff = AutoFiniteDiff()); abstol = 1.0e-11, reltol = 1.0e-11)
        @test SciMLBase.successful_retcode(ad)
        @test SciMLBase.successful_retcode(fd)
        @test ad.u ≈ fd.u atol = 1.0e-10
        @test maximum(abs, residual(ad.u, ode.p)) < 1.0e-10
    finally
        # The nonlinear solve does not run the ODE's instance-management callback.
        for block in (coupled.left, coupled.right)
            ext.reset_instance!(ode.ps[block.wrapper])
        end
        foreach(FMIImport.unloadFMU, fmus)
    end
end
