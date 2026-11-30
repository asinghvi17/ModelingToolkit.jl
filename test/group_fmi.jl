include("shared/mtktestset.jl")

@safetestset "FMI Extension Test" include("fmi/fmi.jl")
@safetestset "FMI Directional Derivatives" include("fmi/directional_derivatives.jl")
