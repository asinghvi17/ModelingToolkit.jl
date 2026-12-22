const _COMPILE_OPTIONS = Dict{Symbol, Int}(
    :off => 0,
    :on => 1,
    :all => 2,
    :min => 3,
)

"""
    CompilerOptions(; optlevel = -1, compile = :default, infer = :default)

Options controlling the Julia compiler for generated functions.

Note that this feature is considered experimental.

# Keywords

- `optlevel::Int = -1`: LLVM optimization level (0-3), or -1 to inherit from the module.
- `compile::Union{Int, Symbol} = :default`: Compilation mode as an integer (0=off, 1=on,
  2=all, 3=min), or -1 to inherit. It also accepts `:off`, `:on`, `:all`, `:min`, and
  `:default`.
- `infer::Union{Int, Bool, Symbol} = :default`: Type inference mode as 0 (off), 1 (on), or
  -1 (inherit). It also accepts `Bool` and `:default`.

# Returns

- `CompilerOptions`: Compiler options suitable for a generated-function constructor.

# Examples

```julia
using ModelingToolkitBase

CompilerOptions(optlevel = 3, compile = :all, infer = true)
```
"""
struct CompilerOptions
    optlevel::Int
    compile::Int
    infer::Int
end

function CompilerOptions(;
        optlevel::Int = -1, compile::Union{Int, Symbol} = :default,
        infer::Union{Int, Bool, Symbol} = :default
    )
    _compile = if compile isa Symbol
        compile === :default ? -1 : get(_COMPILE_OPTIONS, compile) do
                throw(ArgumentError("Invalid compile option: $compile. Valid options: :default, :off, :on, :all, :min"))
        end
    else
        compile
    end
    _infer = if infer isa Symbol
        infer === :default ? -1 :
            throw(ArgumentError("Invalid infer option: $infer. Valid options: :default, true, false"))
    elseif infer isa Bool
        Int(infer)
    else
        infer
    end
    return CompilerOptions(optlevel, _compile, _infer)
end

_has_options(co::CompilerOptions) = co.optlevel != -1 || co.compile != -1 || co.infer != -1

# Normalize an `expression`/`wrap_gfw`-style option (`Val{true}`/`Val{false}` as a type or
# instance, or a `Bool`) to a `Bool`.
_gfo_bool(::Type{Val{B}}) where {B} = B::Bool
_gfo_bool(::Val{B}) where {B} = B::Bool
_gfo_bool(b::Bool) = b

"""
    GeneratedFunctionOptions{expression, wrap_gfw}(; kwargs...)

Options for the code-generation entry points (`generate_rhs`, `generate_jacobian`, ...):
the "output/compile" layer sitting one level above `BuildFunctionWrapperOptions`.
It controls how the generated code is realized (returned as an `Expr` vs compiled to a
callable, and whether wrapped in a `GeneratedFunctionWrapper`) and holds a nested
`Symbolics.CodegenFunctionOptions` (`codegen`) with the low-level code-generation options
threaded down to `build_function_wrapper`.

`expression` and `wrap_gfw` are `Bool` type parameters (each accepts `Val{true}`/`Val{false}`
or a `Bool` in the keyword constructor). Both gate the return type of the generators —
`expression` selects `Expr` vs a compiled callable, `wrap_gfw` selects wrapping in a
`GeneratedFunctionWrapper` — so making them type parameters lets the generators branch on
them statically. All other options are fields, so for a fixed `(expression, wrap_gfw)` the
type is invariant to their values.

# Keyword arguments

- `expression`, `wrap_gfw`: as above (lifted into the type parameters).
- `eval_expression`: whether to `eval` the generated code (vs `RuntimeGeneratedFunctions`).
- `eval_module`: the module used to realize the generated code.
- `compiler_options`: a [`CompilerOptions`](@ref).
- `codegen_function_options`: a `Symbolics.CodegenFunctionOptions` with the code-generation
  options forwarded down to `build_function_wrapper`.
- `chunk_size`, `chunk_eltype`, `require_chunking`: the chunking options (see
  [`BuildFunctionWrapperOptions`](@ref)) forwarded by every generator that takes these options
  to `build_function_wrapper`. `chunk_size = nothing` (the default) keeps each generator's
  own default: automatic stateless chunking of a very large `generate_rhs` and none elsewhere.
  A positive `chunk_size` or `require_chunking = true` opts in to the shared-temporary chunker
  (`require_chunking` alone uses its default target). A generator that cannot chunk a function
  above the threshold throws under `require_chunking` rather than building it whole.
"""
struct GeneratedFunctionOptions{expression, wrap_gfw}
    eval_expression::Bool
    eval_module::Module
    compiler_options::CompilerOptions
    codegen::Symbolics.CodegenFunctionOptions
    chunk_size::Union{Nothing, Int}
    chunk_eltype::Any
    require_chunking::Bool
end

# The positional form without the chunking fields, as before they were added.
function GeneratedFunctionOptions{E, W}(
        eval_expression::Bool, eval_module::Module, compiler_options::CompilerOptions,
        codegen::Symbolics.CodegenFunctionOptions
    ) where {E, W}
    return GeneratedFunctionOptions{E, W}(
        eval_expression, eval_module, compiler_options, codegen, nothing, Float64, false
    )
end

function GeneratedFunctionOptions(;
        expression = Val{true}, wrap_gfw = Val{false},
        eval_expression = false, eval_module = @__MODULE__,
        compiler_options::CompilerOptions = CompilerOptions(),
        codegen_function_options::Symbolics.CodegenFunctionOptions = Symbolics.CodegenFunctionOptions(),
        chunk_size::Union{Nothing, Integer} = nothing, chunk_eltype = Float64,
        require_chunking::Bool = false
    )
    _check_chunk_options(something(chunk_size, -1), chunk_eltype, require_chunking)
    return GeneratedFunctionOptions{_gfo_bool(expression), _gfo_bool(wrap_gfw)}(
        eval_expression, eval_module, compiler_options, codegen_function_options,
        chunk_size === nothing ? nothing : Int(chunk_size), chunk_eltype, require_chunking
    )
end

# Validate chunking options where they are constructed, so a bad `chunk_eltype` is reported
# even when no function is large enough to be chunked.
function _check_chunk_options(chunk_size::Integer, chunk_eltype, require_chunking::Bool)
    require_chunking && chunk_size == 0 &&
        throw(ArgumentError("require_chunking needs a nonzero chunk_size"))
    chunk_eltype isa Type && isconcretetype(chunk_eltype) && isbitstype(chunk_eltype) &&
        chunk_eltype <: Real ||
        throw(ArgumentError("chunk_eltype must be a concrete isbits floating-point or dual type"))
    base_type = chunk_eltype <: ForwardDiff.Dual ? ForwardDiff.valtype(chunk_eltype) : chunk_eltype
    base_type in (Float16, Float32, Float64) ||
        throw(ArgumentError("chunk_eltype must have a Float16, Float32 or Float64 base type"))
    return nothing
end

"""
    chunk_kwargs(opts::GeneratedFunctionOptions, default::Int = 0)

The `chunk_size`, `chunk_eltype` and `require_chunking` keywords that a generator taking
`opts` forwards to [`BuildFunctionWrapperOptions`](@ref). `default` is the generator's own
`chunk_size` when `opts` does not set one (`-1`, automatic, for `generate_rhs`; `0`, off,
elsewhere). `require_chunking` without a `chunk_size` uses the default target.
"""
function chunk_kwargs(opts::GeneratedFunctionOptions, default::Int = 0)
    chunk_size = _default_chunk_size(opts, opts.require_chunking, default)
    return (; chunk_size, chunk_eltype = opts.chunk_eltype, require_chunking = opts.require_chunking)
end

# The chunking options among forwarded problem keywords `kwargs`, as keywords for a
# `GeneratedFunctionOptions` built by a constructor that takes only some options from them.
function chunk_options_from_kwargs(kwargs)
    return (;
        chunk_size = get(kwargs, :chunk_size, nothing),
        chunk_eltype = get(kwargs, :chunk_eltype, Float64),
        require_chunking = get(kwargs, :require_chunking, false),
    )
end

# The `chunk_size` of `opts`, or for none, the default target under `require_chunking` and the
# generator's own `default` otherwise.
function _default_chunk_size(opts::GeneratedFunctionOptions, require_chunking::Bool, default::Int)
    opts.chunk_size === nothing || return opts.chunk_size
    return require_chunking ? -1 : default
end

# Recover the `expression`/`wrap_gfw` switches as `Val` types for dispatch into
# `maybe_compile_function` / for branching in generator bodies.
expression_val(::GeneratedFunctionOptions{E}) where {E} = Val{E}
wrap_gfw_val(::GeneratedFunctionOptions{E, W}) where {E, W} = Val{W}

"""
    ObservedFunctionCache(sys, opts::GeneratedFunctionOptions; steady_state = false)

Build an `ObservedFunctionCache` for `sys`, taking `eval_expression`, `eval_module`,
`checkbounds`, and `optimize` from `opts` (its own `expression` type parameter decides
whether an `Expr` or a live `ObservedFunctionCache` is returned) rather than as separate
keywords. This is the form every `*Function` constructor should use, since they already
have a `GeneratedFunctionOptions` (`opts.codegen` off a `SciMLFunctionOptions`) on hand.
"""
function ObservedFunctionCache(
        sys, opts::GeneratedFunctionOptions{E}; steady_state::Bool = false
    ) where {E}
    (; eval_expression, eval_module, chunk_size, chunk_eltype, require_chunking) = opts
    checkbounds = opts.codegen.checkbounds
    optimize = opts.codegen.optimize
    return if E
        :(
            $ObservedFunctionCache(
                $sys, Dict(), $steady_state, $eval_expression,
                $eval_module, $checkbounds, $optimize, $chunk_size, $chunk_eltype,
                $require_chunking
            )
        )
    else
        ObservedFunctionCache(
            sys, Dict(), steady_state, eval_expression, eval_module, checkbounds,
            optimize, chunk_size, chunk_eltype, require_chunking
        )
    end
end

"""
    ObservedFunctionCache(sys; expression, steady_state, eval_expression, eval_module, checkbounds, optimize)

Backward-compatible keyword constructor, kept for callers that don't have a
`GeneratedFunctionOptions` on hand. Assembles one from the given keywords and forwards to
[`ObservedFunctionCache(sys, ::GeneratedFunctionOptions)`](@ref).
"""
function ObservedFunctionCache(
        sys; expression = Val{false}, steady_state::Bool = false, eval_expression = false,
        eval_module = @__MODULE__, checkbounds = true, optimize = nothing,
    )
    opts = GeneratedFunctionOptions(;
        expression, eval_expression, eval_module,
        codegen_function_options = Symbolics.CodegenFunctionOptions(; checkbounds, optimize)
    )
    return ObservedFunctionCache(sys, opts; steady_state)
end

"""
    SciMLFunctionOptions{expression}(; kwargs...)

Bundle of options shared by the `SciMLBase.*Function` constructors (`ODEFunction`,
`DAEFunction`, `SDEFunction`, `NonlinearFunction`, `OptimizationFunction`,
`DDEFunction`, `SDDEFunction`, `DiscreteFunction`, `ImplicitDiscreteFunction`,
`IntervalNonlinearFunction`, `SemilinearODEFunction`, `ODEInputFunction`). Holds a
nested [`GeneratedFunctionOptions`](@ref) (`codegen`) for the code-generation
options, plus the options specific to assembling a `*Function` (Jacobian/tgrad
requests, sparsity, initialization data, the `u0`/`p`/`t` specialization inputs).

`expression` is a `Bool` **type parameter** (not a field), matching
`GeneratedFunctionOptions`: `SciMLFunctionOptions{true}` requests code generation
that returns an `Expr`, `SciMLFunctionOptions{false}` requests a runtime-callable
function. Everything else is a field, so for a fixed `expression` the type is
invariant to the option *values* — constructors that thread this struct through
are not recompiled per keyword-set, but they *are* specialized (deliberately) on
`expression`. `wrap_gfw` is not exposed here: every `*Function` constructor
builds its `codegen` with `wrap_gfw = Val{true}`, so it is fixed rather than
threaded through as an option.

Not every field is consumed by every constructor (e.g. `OptimizationFunction`
does not consume `analytic`/`initialization_data`; `ODEInputFunction` does not
consume `expression`/`check_compatibility`) — these are documented no-ops on
constructors that don't have a use for them, rather than a reason to keep the
field out of the shared struct. `t` in particular is only relevant for
time-dependent functions; constructors for time-independent problems (e.g.
`NonlinearFunction`, `OptimizationFunction`, `IntervalNonlinearFunction`) simply
don't consume it.

# Keyword arguments

- `u0`, `p`, `t`: the operating point / independent variable inputs used for
  `iip`/`spec` specialization.
- `jac`, `tgrad`, `sparsity`: whether to generate a Jacobian / time-gradient, and
  whether to report Jacobian sparsity.
- `paramjac`: whether to generate the jacobian of the right-hand side with respect
  to the parameters.
- `sparse`: whether generated Jacobians/mass matrices should be sparse.
- `analytic`: an optional analytic solution function.
- `simplify`: whether to run `SymbolicUtils.simplify` on the symbolic
  derivative-related quantities (Jacobians, time-gradients, mass matrices, and,
  for `OptimizationFunction`, cost/constraint gradients and Hessians) after
  differentiation and before code generation. It never affects RHS codegen.
- `initialization_data`: optional `OverrideInitData` for problem initialization.
- `check_compatibility`: whether to validate the system against the target
  `*Function`/`*Problem` type before assembling it.
- `expression`, `eval_expression`, `eval_module`, `compiler_options`, the chunking
  options `chunk_size`, `chunk_eltype` and `require_chunking` (see
  [`GeneratedFunctionOptions`](@ref)), and the `Symbolics.CodegenFunctionOptions` fields
  (`checkbounds`, `optimize`, `nanmath`, `wrap_code`, `iip_config`, `sort_addmul`,
  `similarto`, `outputidxs`, `skipzeros`): forwarded into the nested `codegen`, from which
  the right-hand side, Jacobian, time-gradient and observed functions are generated.

Any other keyword is accepted and silently dropped (forwarded into, and
discarded by, `Symbolics.CodegenFunctionOptions`'s own trailing `kwargs...`).
This is the backward-compatibility escape hatch for the `kwargs...` wrappers
each `*Function` constructor keeps around this struct: unknown keywords —
whether genuinely irrelevant or leaked in from unrelated call sites (e.g.
MTKBase's initialization-problem plumbing, which forwards a problem's keywords
indiscriminately to every constructor it touches) — are ignored rather than
raising a `MethodError`.
"""
struct SciMLFunctionOptions{expression}
    codegen::GeneratedFunctionOptions{expression, true}
    u0::Any
    p::Any
    t::Any
    jac::Bool
    tgrad::Bool
    paramjac::Bool
    sparse::Bool
    sparsity::Bool
    analytic::Any
    simplify::Bool
    initialization_data::Any
    check_compatibility::Bool
end

function SciMLFunctionOptions(;
        u0 = nothing, p = nothing, t = nothing,
        jac::Bool = false, tgrad::Bool = false, paramjac::Bool = false,
        sparse::Bool = false,
        sparsity::Bool = false, analytic = nothing, simplify::Bool = false,
        initialization_data = nothing, expression = Val{false},
        check_compatibility::Bool = true,
        eval_expression::Bool = false, eval_module::Module = @__MODULE__,
        compiler_options::CompilerOptions = CompilerOptions(),
        checkbounds::Bool = false, optimize = nothing,
        nanmath::Bool = true, wrap_code::Tuple = (identity, identity),
        iip_config::NTuple{2, Bool} = (true, true), sort_addmul::Bool = false,
        similarto = nothing, outputidxs = nothing, skipzeros::Bool = false,
        chunk_size::Union{Nothing, Integer} = nothing, chunk_eltype = Float64,
        require_chunking::Bool = false,
        kwargs...,
    )
    E = _gfo_bool(expression)
    # The leftover `kwargs...` here is the backward-compatibility escape hatch: callers of
    # the `*Function` constructors' `kwargs...` wrappers may pass keywords that belong to
    # neither `SciMLFunctionOptions` nor `Symbolics.CodegenFunctionOptions` (e.g. options
    # that only apply to a sibling constructor, or that leak in through MTKBase's
    # initialization-problem plumbing). `CodegenFunctionOptions` has its own trailing
    # `kwargs...` that silently discards anything it doesn't recognize, so nothing needs
    # to be named here for this to be safe — unknown keywords are dropped, not errored on.
    codegen = GeneratedFunctionOptions(;
        expression = Val{E}, wrap_gfw = Val{true}, eval_expression, eval_module,
        compiler_options, chunk_size, chunk_eltype, require_chunking,
        codegen_function_options = Symbolics.CodegenFunctionOptions(;
            nanmath, wrap_code, checkbounds, iip_config, sort_addmul, optimize,
            similarto, outputidxs, skipzeros, kwargs...,
        )
    )
    return SciMLFunctionOptions{E}(
        codegen, u0, p, t, jac, tgrad, paramjac, sparse, sparsity, analytic, simplify,
        initialization_data, check_compatibility,
    )
end

# Recover the `expression` switch as a `Val` type for dispatch/return in method bodies.
expression_val(::SciMLFunctionOptions{E}) where {E} = Val{E}

const _COMPILER_OPTIONS_SUPPORTED = isdefined(Base.Experimental, :set_compile!)

# Fallback modules with module-level compiler options for Julia versions
# that don't support per-method compiler options (Base.Experimental.set_compile!).
# We pre-create modules for the most common combinations:
#   - optimize=0
#   - optimize=1
#   - optimize=0, infer=false
# On Julia versions with per-method support, these modules are still defined
# but without any special compiler options (they are never used in that case).
module _EvalModuleOpt0
    @static if !isdefined(Base.Experimental, :set_compile!)
        Base.Experimental.@compiler_options optimize = 0
        import RuntimeGeneratedFunctions
        RuntimeGeneratedFunctions.init(@__MODULE__)
    end
end
module _EvalModuleOpt1
    @static if !isdefined(Base.Experimental, :set_compile!)
        Base.Experimental.@compiler_options optimize = 1
        import RuntimeGeneratedFunctions
        RuntimeGeneratedFunctions.init(@__MODULE__)
    end
end
module _EvalModuleOpt0NoInfer
    @static if !isdefined(Base.Experimental, :set_compile!)
        Base.Experimental.@compiler_options optimize = 0 infer = false
        import RuntimeGeneratedFunctions
        RuntimeGeneratedFunctions.init(@__MODULE__)
    end
end

"""
    _resolve_fallback_eval_module(co::CompilerOptions)

Return a pre-made module with the appropriate module-level compiler options for the
given `CompilerOptions`. This is used as a fallback on Julia versions that do not support
per-method compiler options. Only a limited set of option combinations is supported;
unsupported combinations will throw an error.
"""
function _resolve_fallback_eval_module(co::CompilerOptions)
    if co.compile != -1
        throw(
            ArgumentError(
                "Non-default `compile` compiler option is not supported on Julia $VERSION. " *
                    "Per-method compiler options require Julia with `Base.Experimental.set_compile!` support."
            )
        )
    end
    if co.optlevel == 0 && co.infer == -1
        return _EvalModuleOpt0
    elseif co.optlevel == 1 && co.infer == -1
        return _EvalModuleOpt1
    elseif co.optlevel == 0 && co.infer == 0
        return _EvalModuleOpt0NoInfer
    else
        throw(
            ArgumentError(
                "The compiler option combination (optlevel=$(co.optlevel), infer=$(co.infer)) " *
                    "is not supported on Julia $VERSION without per-method compiler options. " *
                    "Supported fallback combinations: (optlevel=0), (optlevel=1), (optlevel=0, infer=false)."
            )
        )
    end
end

"""
    $(TYPEDSIGNATURES)

Given a function expression `expr`, return a callable version of it.

# Keyword arguments
- `eval_expression`: Whether to use `eval` to make `expr` callable. If `false`, uses
  RuntimeGeneratedFunctions.jl.
- `eval_module`: The module to `eval` the expression `expr` in. If `!eval_expression`,
  this is the cache and context module for the `RuntimeGeneratedFunction`.
- `compiler_options`: A [`CompilerOptions`](@ref) controlling LLVM optimization level,
  compilation mode, and type inference for the generated function.
"""
function eval_or_rgf(
        expr::Expr; eval_expression = false, eval_module = @__MODULE__,
        compiler_options::CompilerOptions = CompilerOptions()
    )
    if _is_shared_chunk_expr(expr)
        # The scratch is plain data described by literal arguments: construct it directly
        # rather than evaluating code in this (possibly precompiling) module.
        return SharedChunkFunction(
            eval_or_rgf(expr.args[2]; eval_expression, eval_module, compiler_options),
            _chunk_scratch_from_expr(expr.args[3]))
    end
    if _has_options(compiler_options)
        if _COMPILER_OPTIONS_SUPPORTED
            expr = _inject_compiler_options_meta(expr, compiler_options)
        else
            if eval_module !== @__MODULE__
                throw(
                    ArgumentError(
                        "Cannot use both a non-default `eval_module` and non-default `compiler_options` " *
                            "on Julia $VERSION. Per-method compiler options require `Base.Experimental.set_compile!` support."
                    )
                )
            end
            eval_module = _resolve_fallback_eval_module(compiler_options)
        end
    end
    if eval_expression
        return eval_module.eval(expr)
    else
        return drop_expr(RuntimeGeneratedFunction(eval_module, eval_module, expr))
    end
end

eval_or_rgf(::Nothing; kws...) = nothing

function _inject_compiler_options_meta(expr::Expr, co::CompilerOptions)
    if expr.head === :function || expr.head === :->
        body = expr.args[2]
        metas = Expr[]
        co.optlevel != -1 && push!(metas, Expr(:meta, Expr(:optlevel, co.optlevel)))
        co.compile != -1 && push!(metas, Expr(:meta, Expr(:compile, co.compile)))
        co.infer != -1 && push!(metas, Expr(:meta, Expr(:infer, co.infer)))
        if body isa Expr && body.head === :block
            new_body = Expr(:block, metas..., body.args...)
        else
            new_body = Expr(:block, metas..., body)
        end
        return Expr(expr.head, expr.args[1], new_body)
    end
    return expr
end

"""
    $(TYPEDSIGNATURES)

Return the name for the `i`th argument in a function generated by `build_function_wrapper`.
"""
function generated_argument_name(i::Int)
    return Symbol(:__mtk_arg_, i)
end

function compute_array_variable_buffer_idxs(@nospecialize(args); ignore_vars = Set{SymbolicT}(), ignore_arg_idxs = nothing)
    return _compute_array_variable_buffer_idxs(args isa Vector ? args : collect(args), ignore_vars, ignore_arg_idxs)
end

function _compute_array_variable_buffer_idxs(args::Vector, ignore_vars, ignore_arg_idxs = nothing)
    # map array symbolic to an identically sized array where each element is (buffer_idx, idx_in_buffer)
    var_to_arridxs = Dict{SymbolicT, Vector{Tuple{Int, Int}}}()
    for (i, arg) in enumerate(args)
        # filter out non-arrays
        # any element of args which is not an array is assumed to not contain a
        # scalarized array symbolic. This works because the only non-array element
        # is the independent variable
        arg isa AbstractVector{SymbolicT} || continue
        # entire arg-vectors whose decomposition is already accounted for (e.g. the
        # parameter slice, handled via the cached `param_var_to_arridxs`) are skipped
        # here so we never re-run `split_indexed_var`/`get_stable_index` on them.
        ignore_arg_idxs === nothing || i in ignore_arg_idxs && continue

        # go through symbolics
        for (j, var) in enumerate(arg)
            var = unwrap(var)
            # filter out non-array-symbolics
            arrvar, isarr = split_indexed_var(var)
            isarr || continue
            arrvar in ignore_vars && continue
            # get and/or construct the buffer storing indexes
            idxbuffer = get(var_to_arridxs, arrvar, nothing)
            if idxbuffer === nothing
                idxbuffer = map(Returns((0, 0)), SU.stable_eachindex(arrvar))
            end
            idxbuffer[SU.as_linear_idx(SU.shape(arrvar), get_stable_index(var))] = (i, j)
            var_to_arridxs[arrvar] = idxbuffer
        end
    end

    return var_to_arridxs
end

function array_variable_buffer_idxs_to_assignments(
        var_to_arridxs::Dict{SymbolicT, Vector{Tuple{Int, Int}}};
        argument_name = generated_argument_name, buffer_offset = 0,
        filter_vars = nothing,
    )
    assignments = Assignment[]
    for (arrvar, idxs) in var_to_arridxs
        filter_vars === nothing || arrvar in filter_vars || continue
        # all elements of the array need to be present in `args` to form the
        # reconstructing assignment
        any(iszero ∘ first, idxs) && continue

        var_size_expr = Expr(:tuple)
        sharrvar = SU.shape(arrvar)
        for ax in sharrvar
            push!(var_size_expr.args, length(ax))
        end

        # if they are all in the same buffer, we can take a shortcut and `view` into it
        if allequal(Iterators.map(first, idxs))
            buffer_idx = first(first(idxs)) + buffer_offset
            idxs = map(last, idxs)
            shape = SU.ShapeVecT((1:length(idxs),))
            # if all the elements are contiguous and ordered, turn the array of indexes into a range
            # to help reduce allocations
            if first(idxs) < last(idxs) && vec(idxs) == first(idxs):last(idxs)
                expr = Expr(:call, view, argument_name(buffer_idx), first(idxs):last(idxs))
            elseif vec(idxs) == first(idxs):-1:last(idxs)
                expr = Expr(:call, view, argument_name(buffer_idx), first(idxs):-1:last(idxs))
            elseif length(idxs) <= 16
                expr = Expr(:call, SVector)
                append!(expr.args, idxs)
                expr = Expr(:call, view, argument_name(buffer_idx), expr)
            else
                expr = Expr(:call, view, argument_name(buffer_idx), idxs)
            end
        else
            if length(idxs) <= 16
                expr = Expr(:call, SVector)
            else
                expr = Expr(:vect)
            end
            for idx in idxs
                i, j = idx
                push!(expr.args, Expr(:ref, argument_name(i), j))
            end
        end
        expr = Expr(:call, reshape, expr, var_size_expr)
        if any(!isone ∘ first, sharrvar)
            expr_origin = Expr(:call, Origin)
            for ax in sharrvar
                push!(expr_origin.args, first(ax))
            end
            expr = Expr(:call, expr_origin, expr)
        end
        push!(assignments, Assignment(arrvar, expr))
    end

    return assignments
end

"""
    $(TYPEDSIGNATURES)

Given the arguments to `build_function_wrapper`, return a list of assignments which
reconstruct array variables if they are present scalarized in `args`.

# Keyword Arguments

- `argument_name` a function of the form `(::Int) -> Symbol` which takes the index of
  an argument to the generated function and returns the name of the argument in the
  generated function.
"""
function array_variable_assignments(
        @nospecialize(args...); ignore_vars = Set{SymbolicT}(), filter_vars = nothing,
        argument_name = generated_argument_name, buffer_offset = 0, ignore_arg_idxs = nothing
    )
    var_to_arridxs = compute_array_variable_buffer_idxs(args; ignore_vars, ignore_arg_idxs)
    return array_variable_buffer_idxs_to_assignments(var_to_arridxs; argument_name, buffer_offset, filter_vars)
end

function find_recordvars_is_atomic(ex::SymbolicT)
    return SU.default_is_atomic(ex) && Symbolics.issymstruct(ex)
end

function find_recordvars_recurse(ex::SymbolicT)
    return iscall(ex) && !is_symstruct_field(ex) && find_arrvars_recurse(ex)
end

function search_record_arguments!(buffer, expr)
    SU.search_variables!(
        buffer, expr; is_atomic = find_recordvars_is_atomic, recurse = find_recordvars_recurse
    )
    return nothing
end

function substitute_record_arguments(ir, expr, rules)
    isempty(rules) && return expr
    return SU.IRSubstituter{false}(ir, rules; filterer = find_recordvars_recurse)(expr)
end

function expand_codegen_record!(rules, active, ir, record, supplied, obs_subber)
    root, _ = record_key_root(record)
    (haskey(rules, record) || record in supplied || root in supplied) && return
    record in active && throw(ArgumentError(lazy"Cyclic dependencies in the leaves of $record."))
    push!(active, record)

    value = obs_subber(record_as_literal(record))
    dependencies = Set{SymbolicT}()
    search_record_arguments!(SU.IRStructureSearchBuffer(ir, dependencies), value)
    for dependency in dependencies
        expand_codegen_record!(rules, active, ir, dependency, supplied, obs_subber)
    end
    rules[record] = substitute_record_arguments(ir, value, rules)
    delete!(active, record)
    return nothing
end

function lower_codegen_record_arguments(ir, expr, args::Vector{Any}, extra_assignments, pref, obs_subber)
    records = Set{SymbolicT}()
    search = SU.IRStructureSearchBuffer(ir, records)
    search_record_arguments!(search, expr)
    isempty(records) && return expr

    supplied = Set{SymbolicT}()
    for arg in args
        if arg isa SymbolicT
            push!(supplied, arg)
        elseif arg isa AbstractArray{SymbolicT}
            union!(supplied, arg)
        end
    end
    for assignment in Iterators.flatten((extra_assignments, something(pref, ())))
        assignment isa Assignment || continue
        lhs = assignment.lhs
        lhs isa SymbolicT && push!(supplied, lhs)
    end

    rules = Dict{SymbolicT, SymbolicT}()
    active = Set{SymbolicT}()
    for record in records
        expand_codegen_record!(rules, active, ir, record, supplied, obs_subber)
    end
    return substitute_record_arguments(ir, expr, rules)
end

"""
    $(TYPEDSIGNATURES)

Check if the variable `var` is a delayed variable, where `iv` is the independent
variable.
"""
function isdelay(var, iv)
    iv === nothing && return false
    if iscall(var) && ModelingToolkitBase.isoperator(var, Differential)
        return isdelay(arguments(var)[1], iv)
    end
    isvariable(var) || return false
    isparameter(var) && return false
    if iscall(var) && !ModelingToolkitBase.isoperator(var, SU.Operator)
        args = arguments(var)
        length(args) == 1 || return false
        arg = args[1]
        isequal(arg, iv) && return false
        iscall(arg) || return true
        issym(operation(arg)) && !iscalledparameter(arg) && return false
        return true
    end
    return false
end

"""
The argument of generated functions corresponding to the history function.
"""
const DDE_HISTORY_FUN = SSym(:___history___; type = SU.FnType{Tuple{Any, <:Real}, Vector{Real}, Nothing}, shape = SU.Unknown(1))
const BVP_SOLUTION = SSym(:__sol__; type = SU.FnType{Tuple{<:Real}, Vector{Real}, Nothing}, shape = SU.Unknown(1))
const DDE_AT_IDX_SYM = SSym(:__delayvar_idxₘₜₖ; type = Int, shape = UnitRange{Int}[])
const DDE_DELAY_SYM = SSym(:__delayxₘₜₖ; type = Real, shape = UnitRange{Int}[])

"""
    $(TYPEDSIGNATURES)

Turn delayed unknowns in `eqs` into calls to `DDE_HISTORY_FUNCTION`.

# Arguments

- `sys`: The system of DDEs.
- `eqs`: The equations to convert.

# Keyword Arguments

- `param_arg`: The name of the variable containing the parameter object.
- `histfn`: The history function to use for codegen, called as `histfn(p, t)`
"""
function delay_to_function(
        sys::AbstractSystem, eqs = full_equations(sys); param_arg = MTKPARAMETERS_ARG, histfn = DDE_HISTORY_FUN
    )
    return delay_to_function(
        eqs,
        get_iv(sys),
        Dict{Any, Int}(operation(s) => i for (i, s) in enumerate(unknowns(sys))),
        parameters(sys),
        histfn; param_arg
    )
end
function delay_to_function(eqs::Vector, iv, sts, ps, h; param_arg = MTKPARAMETERS_ARG)
    return delay_to_function.(eqs, (iv,), (sts,), (ps,), (h,); param_arg)
end
function delay_to_function(eq::Equation, iv, sts, ps, h; param_arg = MTKPARAMETERS_ARG)
    return delay_to_function(eq.lhs, iv, sts, ps, h; param_arg) ~ delay_to_function(
        eq.rhs, iv, sts, ps, h; param_arg
    )
end
function delay_to_function(expr, iv, sts, ps, h; param_arg = MTKPARAMETERS_ARG)
    if isdelay(expr, iv)
        v = operation(expr)
        time = arguments(expr)[1]
        idx = sts[v]
        return term(getindex, h(param_arg, time), idx, type = Real)
    elseif iscall(expr)
        return maketerm(
            typeof(expr),
            operation(expr),
            map(x -> delay_to_function(x, iv, sts, ps, h; param_arg), arguments(expr)),
            metadata(expr)
        )
    else
        return expr
    end
end

function __search_dervars_recurse(x::SymbolicT)
    return iscall(x) && Moshi.Match.@match x begin
        BSImpl.Term(; f) && if f isa Operator end => false
        _ => true
    end
end

struct ParameterArrayAssignments
    var_to_arridxs::Dict{SymbolicT, Vector{Tuple{Int, Int}}}
end

function should_invalidate_mutable_cache_entry(::Type{ParameterArrayAssignments}, patch::NamedTuple)
    return haskey(patch, :ps)
end

function find_arrvars_is_atomic(ex::SymbolicT)
    return SU.default_is_atomic(ex) && Symbolics.isarraysymbolic(ex)
end

# Chunking of very large in-place functions, see the `chunk_size` option of
# `BuildFunctionWrapperOptions`. Sizes are counted in reachable `IRStructure` statements.
const DEFAULT_CHUNK_THRESHOLD = 20000
const DEFAULT_CHUNK_SIZE = 500
# Automatic chunking is skipped if the helpers' sub-IRs together are larger than this multiple
# of the whole function's IR, i.e. if they would recompute too many shared subexpressions.
const DEFAULT_MAX_CHUNK_DUPLICATION = 1.25

# An atomic term can hold a non-constant index (`x[k]`, `Pre(x[k])`, `y(t - τ[k])`),
# and codegen needs the indexed array, so only elements with constant indices stop the search
function find_arrvars_recurse(ex::SymbolicT)
    return !SU.default_is_atomic(ex) || !has_const_int_indices(ex)
end

"""
    BuildFunctionWrapperOptions(; kwargs...)

Options for [`build_function_wrapper`](@ref). Bundles the wrapper-specific options
together with a nested `Symbolics.CodegenFunctionOptions` (the `codegen` field)
holding the code-generation options that are ultimately forwarded to
`codegen_function`.

Threading a single `BuildFunctionWrapperOptions` (one concrete type) instead of a
`kwargs...` bundle means the body of `build_function_wrapper` is compiled once
regardless of which options are set. Keeping the code-generation options in a
nested `CodegenFunctionOptions` means that if `codegen_function` gains new options
this struct does not need to change — they ride along inside `codegen`.

The keyword constructor mirrors the historical keyword arguments of
`build_function_wrapper`. The code-generation options (including `wrap_code` and
`optimize`) are collected into the nested `codegen`. `build_function_wrapper` reads
`wrap_code`/`optimize` from `codegen` and writes the transformed values back — the
composed `wrap_code`, the resolved `optimize`, and the `output_type`-derived
`similarto` — before calling `codegen_function`. Keywords not recognized by
`CodegenFunctionOptions` are ignored, matching the previous behaviour.

# Keyword Arguments

- `p_start`, `p_end`: Denotes the indexes in `args` where the buffers of the splatted
  `MTKParameters` object are present. These are collapsed into a single argument and
  destructured inside the function. `p_start` must also be provided for non-split systems
  since it is used by `wrap_delays`.
- `u_arg`: The index in `args` of the argument corresponding to `unknowns(sys)` (the `u`
  vector). If `-1` (the default), the u vector is not treated specially. Otherwise, the
  argument must be a `Vector` and is wrapped in a `DestructuredArgs` with the common
  identifier `MTKUNKNOWNS_ARG`, giving it the predictable name `___mtkunknowns___`.
- `compress_args`: A list of argument ranges that end before `p_start`.
  Each range will be compressed into a single argument to the function. For example,
  If there are 5 elements in `args` and `compress_args = [2:3]`, then the generated function
  will take 4 arguments, where the second should be an indexable collection of the second
  and third elements in `args`.
- `wrap_delays`: Whether to transform delayed unknowns of `sys` present in `expr` into
  calls to a history function. The history function is added to the list of arguments
  right before parameters, at the index `p_start`.
- `histfn`: The history function to use for transforming delayed terms. For any delayed
  term `x(expr)`, this is called as `histfn(p, expr)` where `p` is the parameter object.
- `histfn_symbolic`: The symbolic history function variable to add as an argument to the
  generated function.
- `create_bindings`: Whether to explicitly destructure arrays of symbolics present in
  `args` in the generated code. If `false`, all usages of the individual symbolics will
  instead call `getindex` on the relevant argument. This is useful if the generated
  function writes to one of its arguments and expects subsequent code to use the new
  values. Note that the collapsed `MTKParameters` argument will always be explicitly
  destructured regardless of this keyword argument.
- `output_type`: The type of the output buffer. If `mkarray` (see below) is `nothing`,
  this will be passed to the `similarto` argument of `build_function`. If `output_type`
  is `Tuple`, `expr` will be wrapped in `SymbolicUtils.Code.MakeTuple` (regardless of
  whether it is scalar or an array).
- `mkarray`: A function which accepts `expr` and `output_type` and returns a code
  generation object similar to `MakeArray` or `MakeTuple` to be used to generate
  code for `expr`.
- `wrap_mtkparameters`: Whether to collapse parameter buffers for a split system into a
  argument.
- `extra_assignments`: Extra `Assignment` statements to prefix to `expr`, after all other
  assignments.
- `chunk_size`: `0` (the default) disables chunking.
  A negative value is automatic chunking: a vector function reaching more than
  `$DEFAULT_CHUNK_THRESHOLD` statements is split into stateless helpers of about
  `$DEFAULT_CHUNK_SIZE` statements that each build a slice of the output, unless they would
  recompute too many shared subexpressions. This is what `generate_rhs` does by default.
  A positive value (or `require_chunking`) opts in to the shared-temporary chunker: a dense
  `Array` function (vector or matrix) above that reachable-IR threshold (`$DEFAULT_CHUNK_THRESHOLD`
  with `require_chunking` alone) is partitioned into helpers of about that many emitted
  statements (`$DEFAULT_CHUNK_SIZE`). Computations retain their original order and are emitted
  once; typed scalar temporaries needed by later helpers use preallocated scratch.
  A live non-scalar, nested control flow or array kernel can exceed the target.
  Plain `Array` output containers support both variants; when the container is
  inferred, only the in-place variant is split. Out-of-place evaluation allocates
  its result as usual. The resulting `SharedChunkFunction` owns mutable scratch and is
  neither reentrant nor safe for concurrent calls; `copy` or `deepcopy` it (or the
  function wrapper holding it) for each independent caller, e.g. each thread.
- `chunk_eltype`: Base floating-point type (`Float16`, `Float32` or `Float64`,
  default `Float64`) of real scratch. Each slot preallocates a value and 15
  ForwardDiff partials, with a scalar/dual tag to retain the original type of
  parameter-only intermediates. A concrete non-nested dual type reserves its own
  width and base type instead. One concrete dual type per invocation is detected
  from the arguments and numeric parameter buffers. Nested/mixed dual types,
  excess width, incompatible stored scalars and ReverseDiff tracked values fail
  explicitly, without conversion or per-call scratch allocation. Integer and
  boolean temporaries use separate typed slots. Built-in scalar n-ary `+`/`*`
  retain Base's exact left-fold order during AD without its boxed vararg fallback;
  non-scalar calls retain ordinary dispatch.
  Integer, `Bool` and lower-precision float values held by a real temporary are stored
  exactly as the base type.
- `require_chunking`: Fail with `ArgumentError` when a function above the threshold
  cannot be partitioned: an unsupported output shape (sparse arrays, tuples, scalars),
  container, indexing or code-generation option, scope control, definition form, or
  no legal cut. Functions below the threshold stay whole whatever their shape. This is
  not a hard size cap. Specify a plain `Array` container via `output_type` or
  `similarto` to require chunking of both function variants.
- `codegen_function_options`: A [`Symbolics.CodegenFunctionOptions`](@ref) holding the
  code-generation options forwarded to `codegen_function`. `build_function_wrapper` reads
  `wrap_code` and `optimize` from it and writes the transformed values back (the composed
  `wrap_code`, the resolved `optimize`, and the `output_type`-derived `similarto`) before
  generating code. The backwards-compatible keyword form of `build_function_wrapper`
  assembles this from loose keyword arguments; direct callers of this constructor must pass
  a fully-formed `CodegenFunctionOptions` (the constructor accepts no other keywords).
"""
struct BuildFunctionWrapperOptions
    p_start::Int
    # `nothing` means "resolve from `sys`/`args` in the struct-based method"
    p_end::Union{Nothing, Int}
    compress_args::Vector{UnitRange{Int}}
    non_standard_param_layout::Bool
    u_arg::Int
    # `nothing` means "resolve to `is_dde(sys)` in the struct-based method"
    wrap_delays::Union{Nothing, Bool}
    histfn::Any
    histfn_symbolic::SymbolicT
    create_bindings::Bool
    output_type::Any
    mkarray::Any
    wrap_mtkparameters::Bool
    extra_assignments::Vector{Assignment}
    n_param_buffers::Union{Nothing, Int}
    chunk_size::Int
    chunk_eltype::Any
    require_chunking::Bool
    codegen::Symbolics.CodegenFunctionOptions
end

function BuildFunctionWrapperOptions(;
        p_start::Integer = 2, p_end = nothing, compress_args = UnitRange{Int}[],
        non_standard_param_layout = false, u_arg::Integer = -1, wrap_delays = nothing,
        histfn = DDE_HISTORY_FUN, histfn_symbolic = histfn,
        create_bindings = false, output_type = nothing, mkarray = nothing,
        wrap_mtkparameters = true, extra_assignments = Assignment[],
        n_param_buffers = nothing, chunk_size::Integer = 0, chunk_eltype = Float64, require_chunking::Bool = false,
        codegen_function_options::Symbolics.CodegenFunctionOptions = Symbolics.CodegenFunctionOptions()
    )
    # The constructor only accepts valid `build_function_wrapper` options; there is no
    # `kwargs...` sink. Code-generation options are supplied as a fully-formed
    # `CodegenFunctionOptions` via `codegen_function_options` (`build_function_wrapper` reads
    # `wrap_code`/`optimize` from it and writes the transformed values back before calling
    # `codegen_function`). The backwards-compatible keyword form of `build_function_wrapper`
    # is responsible for assembling that `CodegenFunctionOptions` from loose keywords.
    _check_chunk_options(chunk_size, chunk_eltype, require_chunking)
    return BuildFunctionWrapperOptions(
        p_start, p_end, compress_args, non_standard_param_layout, u_arg, wrap_delays,
        histfn, histfn_symbolic, create_bindings, output_type, mkarray,
        wrap_mtkparameters, extra_assignments, n_param_buffers, chunk_size, chunk_eltype, require_chunking,
        codegen_function_options
    )
end

"""
    build_function_wrapper(sys::AbstractSystem, expr, args...; kwargs...)

Backwards-compatibility keyword-argument form of `build_function_wrapper`. The keyword
arguments (documented on `BuildFunctionWrapperOptions`) are bundled into a
`BuildFunctionWrapperOptions` and forwarded to the primary method,
[`build_function_wrapper(sys, expr, args, opts::BuildFunctionWrapperOptions)`](@ref). This
method exists only for backwards compatibility; new code should construct a
`BuildFunctionWrapperOptions` and call that method directly.
"""
Base.@nospecializeinfer function build_function_wrapper(
        sys::AbstractSystem, @nospecialize(expr), @nospecialize(args...); p_start = 2,
        p_end = nothing, compress_args = UnitRange{Int}[],
        non_standard_param_layout = false, u_arg::Integer = -1,
        wrap_delays = is_dde(sys), histfn = DDE_HISTORY_FUN, histfn_symbolic = histfn,
        wrap_code = (identity, identity),
        create_bindings = false, @nospecialize(output_type::Union{Nothing, Type} = nothing), mkarray = nothing,
        wrap_mtkparameters = true, extra_assignments = Assignment[],
        n_param_buffers::Int = -1, chunk_size::Integer = 0, chunk_eltype = Float64, require_chunking::Bool = false,
        optimize = nothing, @nospecialize(kwargs...)
    )
    # Thin, backwards-compatible keyword entry point: bundle the options into a single
    # `BuildFunctionWrapperOptions` (computing the `sys`-dependent defaults here, where
    # `sys`/`args` are in scope) and dispatch to the struct-based method below, whose body
    # is compiled once regardless of the options. This shim is the one place that accepts
    # loose code-generation keywords: `wrap_code` and `optimize` (which the struct-based
    # method reads back out of `codegen`) together with any other keywords in `kwargs...`
    # ride into a `CodegenFunctionOptions` (which drops any it does not recognize) passed
    # via `codegen_function_options`.
    opts = BuildFunctionWrapperOptions(;
        p_start, p_end, compress_args, non_standard_param_layout, u_arg, wrap_delays,
        histfn, histfn_symbolic, create_bindings, output_type, mkarray,
        wrap_mtkparameters, extra_assignments, n_param_buffers, chunk_size, chunk_eltype, require_chunking,
        codegen_function_options = Symbolics.CodegenFunctionOptions(; wrap_code, optimize, kwargs...)
    )
    return build_function_wrapper(sys, expr, collect(Any, args), opts)
end

# An explicitly requested container is chunked only if it is a plain `Array` (`nothing`, the
# container of the runtime arguments, is handled by each chunker): the `vcat` of the slices
# would lose or duplicate the metadata of labelled and static containers.
_is_plain_array_type(::Nothing) = true
_is_plain_array_type(T) = T isa Type && T <: Array

# Automatic chunking (a negative `chunk_size` without `require_chunking`, the default of
# `generate_rhs`) uses the stateless slice chunker below: each helper is an ordinary generated
# function, so the result is safe to share between threads and copies, and works for any
# argument types. The shared-temporary chunker (`shared_chunking.jl`), whose evaluators own
# mutable scratch, runs only when chunking is explicitly requested.

# Contiguous slices of the output vector `expr`, each reaching about `target` statements of
# `ir`, or `nothing` if the function should not be chunked. Only the statements reachable from
# the elements of `expr` are counted (a graph traversal, `ir` is typically shared with much
# unrelated work), and each slice is grown element by element until its own reachable
# statements, which are exactly what its helper has to compile, reach `target`.
function _chunk_ranges(ir::IRStructure{VartypeT}, expr, chunk_size::Int)
    chunk_size == 0 && return nothing
    expr isa AbstractVector{SymbolicT} || return nothing
    auto = chunk_size < 0
    target = auto ? DEFAULT_CHUNK_SIZE : chunk_size
    idxs = map(Base.Fix1(getindex, ir), expr)
    nverts = length(ir)
    visited = falses(nverts)
    reachable = Int32[]
    for idx in idxs
        visited[idx] && continue
        SU.get_reachability!(reachable, ir, idx; visited)
        visited[idx] = true
        push!(reachable, idx)
    end
    total = length(reachable)
    total > (auto ? DEFAULT_CHUNK_THRESHOLD : target) || return nothing

    ranges = UnitRange{Int}[]
    chunked = 0
    start = 1
    empty!(reachable)
    fill!(visited, false)
    for (i, idx) in enumerate(idxs)
        if !visited[idx]
            SU.get_reachability!(reachable, ir, idx; visited)
            visited[idx] = true
            push!(reachable, idx)
        end
        if length(reachable) >= target || i == length(idxs)
            push!(ranges, start:i)
            chunked += length(reachable)
            start = i + 1
            empty!(reachable)
            fill!(visited, false)
        end
    end
    length(ranges) > 1 || return nothing
    # Helpers recompute the statements shared between slices.
    auto && chunked > DEFAULT_MAX_CHUNK_DUPLICATION * total && return nothing
    return ranges
end

# Combine the helper functions `helpers` (generated anonymous `:function` expressions with the
# same signature) into one function with that signature. The in-place version calls each
# helper in turn and returns `out`, the out-of-place version `vcat`s the results of the helpers.
function _call_chunks(helpers::Vector{Expr}, iip::Bool)
    signature = helpers[1].args[1]
    all(arg -> arg isa Symbol, signature.args) || return nothing
    body = Expr(:block)
    results = Expr(:call, :vcat)
    for helper in helpers
        call = Expr(:call, helper)
        append!(call.args, signature.args)
        push!(iip ? body.args : results.args, call)
    end
    push!(body.args, iip ? signature.args[1] : results)
    return Expr(:function, signature, body)
end

# Build `expr` as the `chunk_ranges` slices, each by a recursive call of
# `build_function_wrapper` that makes its own minimal IR, and combine the helpers. Returns
# `nothing` if the helpers cannot be combined. The out-of-place function is the `vcat` of the
# slices only if the container type is given explicitly as a plain `Array`; otherwise it is the
# ordinary whole-function one, since its container is decided by the runtime arguments and
# `vcat` of the slices would not preserve it (it is only compiled if called).
function _build_chunked(sys, expr, args, opts::BuildFunctionWrapperOptions, chunk_ranges)
    vcat_oop = opts.output_type !== nothing || opts.codegen.similarto !== nothing
    helper_iip_config = (vcat_oop, true)
    oop_helpers = Expr[]
    iip_helpers = Expr[]
    for range in chunk_ranges
        helper_opts = setproperties(
            opts, (;
                chunk_size = 0, require_chunking = false,
                codegen = setproperties(
                    opts.codegen, (; outputidxs = collect(range), iip_config = helper_iip_config)
                ),
            )
        )
        oop, iip = build_function_wrapper(sys, expr[range], args, helper_opts)
        vcat_oop && push!(oop_helpers, oop)
        push!(iip_helpers, iip)
    end
    iip = _call_chunks(iip_helpers, true)
    iip === nothing && return nothing
    if vcat_oop
        oop = _call_chunks(oop_helpers, false)
    else
        whole_opts = setproperties(
            opts, (;
                chunk_size = 0, require_chunking = false,
                codegen = setproperties(opts.codegen, (; iip_config = (true, false))),
            )
        )
        oop = build_function_wrapper(sys, expr, args, whole_opts)[1]
    end
    oop === nothing && return nothing
    return oop, iip
end

# The number of `ir` statements reachable from the symbolic values in `expr` (an array, a
# tuple, a scalar or nothing) and from the right-hand sides of `extra_assignments` (which can
# carry all of a function's computation, with `expr === nothing`), as the chunking threshold
# counts them.
function _chunk_ir_size(ir::IRStructure{VartypeT}, expr, extra_assignments = ())
    leaves = SymbolicT[]
    _chunk_ir_leaves!(leaves, expr)
    nexpr = length(leaves)
    for a in extra_assignments
        rhs = a.rhs
        _chunk_ir_leaves!(leaves, rhs isa SU.Code.SetArray ? rhs.elems : rhs)
    end
    # The extra assignments' values are not in `ir` yet (`expr`'s are).
    for i in (nexpr + 1):length(leaves)
        SU.populate_ir!(ir, leaves[i])
    end
    isempty(leaves) && return 0
    return length(SU.subset_ir(ir, leaves))
end

# Whether `build_function_wrapper` treats a function as a chunking target: it has an in-place
# variant writing an array output into a dense `Array` container (when one is given), or it has
# no output expression and writes through its extra assignments. See `build_function_wrapper`.
function _is_chunk_target(expr, opts::BuildFunctionWrapperOptions)
    # A function without an output expression does all its work in its extra assignments,
    # e.g. writes into an output argument (the semiquadratic split right-hand sides): it is
    # in-place by construction, whichever variants are built.
    expr === nothing && return !isempty(opts.extra_assignments)
    opts.codegen.iip_config[2] || return false
    _is_plain_array_type(opts.output_type) && _is_plain_array_type(opts.codegen.similarto) ||
        return false
    return expr isa AbstractArray || symbolic_type(expr) == ArraySymbolic()
end
_chunk_ir_leaves!(out, x::SymbolicT) = push!(out, x)
_chunk_ir_leaves!(out, x::Union{AbstractArray, Tuple}) = (foreach(y -> _chunk_ir_leaves!(out, y), x); out)
_chunk_ir_leaves!(out, x::Pair) = _chunk_ir_leaves!(out, last(x))
_chunk_ir_leaves!(out, x) = out

include("shared_chunking.jl")

# An element of an array expression read at constant indices, `getindex(A, i...)`, is
# generated as written: `A` is computed as a new array, and the element read from it. When the
# element is an operation on the elements of `A`'s operands, it can be computed from those
# instead, which allocates nothing: for an elementwise `A` (a broadcast, a sum or difference of
# arrays, a scalar multiple, an array divided by a scalar, or a choice `ifelse(c, A, B)` of
# arrays) the same operation on the operands' elements at those indices; for an array literal
# the value at that position; for a matrix product the sum of products along a row and a
# column; for a normalized vector the element divided by the vector's norm. Such reads come from the
# model's own expressions (e.g. `(k * v)[1]`), and from substituting an array observed or
# bound parameter into its indexed uses: a binding `a = (p - q) / norm(p - q)` read as `a[1]`
# becomes `getindex((p - q) / norm(p - q), 1)`. `compute_array_reads` rewrites every such
# read in a function's expressions, here into `(p[1] - q[1]) / norm(p - q)`. Operands that
# are none of these are read at the indices as before.

# The size of `shape`, when all of its axes start at 1: `()` for a scalar, `nothing` for an
# unknown shape or other axes.
function _one_based_size(shape)
    shape isa SU.Unknown && return nothing
    SU.is_array_shape(shape) || return ()
    all(r -> first(r) == 1, shape) || return nothing
    return Tuple(length(r) for r in shape)
end

_in_bounds(idxs, sz) =
    length(idxs) == length(sz) && all(k -> 1 <= idxs[k] <= sz[k], eachindex(idxs))

# The element of `x` at `idxs`: a scalar operand as it is, the computed element (see
# `_computed_element`), or else the read `x[idxs...]`. `nothing` when `x` has an unknown or
# offset shape, or `idxs` is not a full in-bounds index of it.
function _array_element(
    x::SymbolicT,
    idxs::Vector{Int},
    budget = Ref(256),
    cache = IdDict{Any,Dict{Tuple,Any}}(),
)
    sz = _one_based_size(SU.shape(x))
    sz === nothing && return nothing
    isempty(sz) && return unwrap_const(x)
    _in_bounds(idxs, sz) || return nothing
    element = _computed_element(x, sz, idxs, budget, cache)
    element === nothing || return element
    # An unsupported broadcast can have effects or array-valued elements. Preserve
    # the whole outer read rather than duplicating it in a product or normalization.
    iscall(x) && operation(x) === broadcast && return nothing
    # Preserve the read as a term: eager indexing may execute a broadcast function.
    args = Any[x]
    append!(args, idxs)
    return maketerm(typeof(x), getindex, args, nothing)
end

_safe_read_broadcast_function(g) = g === (+) || g === (-) || g === (*) || g === (/)

# The element at `idxs` of the array `x` of size `sz`, computed from the elements of its
# operands, or `nothing` if `x` is not an array literal, a matrix product or elementwise.
# An `ifelse` chooses between two arrays of the size of `x` by a scalar condition.
# A broadcast or `+`/`-` operand must be a scalar or have the size of `x` (a broadcast that
# extends a singleton dimension is not rewritten). `*` is elementwise with a single array
# operand, and a matrix product with two: a matrix and a vector or matrix. `/` is elementwise
# with an array numerator and a scalar denominator.
function _computed_element(
    x::SymbolicT,
    sz::Tuple,
    idxs::Vector{Int},
    budget = Ref(256),
    cache = IdDict{Any,Dict{Tuple,Any}}(),
)
    # Array operands can also form a DAG. Reuse each element expansion, including failures,
    # rather than walking shared operand subtrees once per path through that DAG.
    entries = get!(cache, x) do
        Dict{Tuple,Any}()
    end
    key = (sz, Tuple(idxs))
    haskey(entries, key) && return entries[key]
    value = _computed_element_uncached(x, sz, idxs, budget, cache)
    entries[key] = value
    return value
end

function _computed_element_uncached(x, sz, idxs, budget, cache)
    iscall(x) || return nothing
    f = operation(x)
    f isa SymbolicT && return nothing
    args = arguments(x)
    f === SU.array_literal && return _literal_element(args, sz, idxs)
    if f === LinearAlgebra.normalize
        # `normalize(v)` (the 2-norm) of a vector: `v[i] / norm(v)`. `normalize` multiplies by
        # `inv(norm(v))` instead when the norm is at least
        # `inv(prevfloat(Inf))`, which can differ in the last bit.
        length(args) == 1 && length(sz) == 1 || return nothing
        v = _array_element(args[1], idxs, budget, cache)
        v === nothing && return nothing
        return v / LinearAlgebra.norm(args[1])
    end
    if f === ifelse
        length(args) == 3 && _one_based_size(SU.shape(args[1])) == () || return nothing
        _one_based_size(SU.shape(args[2])) == sz == _one_based_size(SU.shape(args[3])) ||
            return nothing
        a = _array_element(args[2], idxs, budget, cache)
        b = _array_element(args[3], idxs, budget, cache)
        (a === nothing || b === nothing) && return nothing
        return ifelse(unwrap_const(args[1]), a, b)
    end
    if f === broadcast
        g = unwrap_const(args[1])
        # Only known scalar arithmetic is safe to invoke symbolically. In particular,
        # user functions may branch, have effects, or return arrays.
        _safe_read_broadcast_function(g) || return nothing
        for operand in Iterators.drop(args, 1)
            value = unwrap_const(operand)
            (value isa Ref || value isa Tuple) && return nothing
        end
        operands = collect(Iterators.drop(args, 1))
    elseif f === (+) || f === (-) || f === (*) || f === (/)
        g = f
        operands = collect(args)
    else
        return nothing
    end
    sizes = Any[]
    for operand in operands
        osz = _one_based_size(SU.shape(operand))
        osz === nothing && return nothing
        push!(sizes, osz)
    end
    isarray = map(!isempty, sizes)
    if f === (*) && count(isarray) == 2 && length(operands) == 2
        return _product_element(operands, sizes, sz, idxs, budget, cache)
    end
    all(s -> isempty(s) || s == sz, sizes) || return nothing
    if f === (*)
        count(isarray) == 1 || return nothing
    elseif f === (/)
        length(operands) == 2 && isarray[1] && !isarray[2] || return nothing
    elseif f === (+) || f === (-)
        all(isarray) || return nothing
    end
    (g === (-) || g === (/)) && length(operands) > 2 && return nothing
    elements = Any[]
    for operand in operands
        element = _array_element(operand, idxs, budget, cache)
        element === nothing && return nothing
        push!(elements, element)
    end
    return length(elements) == 1 ? g(only(elements)) : foldl(g, elements)
end

# `SymbolicUtils.array_literal(sz, values...)`: the value at `idxs`, in column-major order.
function _literal_element(args, sz, idxs)
    unwrap_const(args[1]) == sz && length(args) == 1 + prod(sz) || return nothing
    return unwrap_const(args[1+LinearIndices(sz)[CartesianIndex(Tuple(idxs))]])
end

# `A * B` of a matrix `A` (n×m) and a vector (m) or matrix (m×k) `B`: the sum over `j` of
# `A[i, j] * B[j]` (or `B[j, l]`).
function _product_element(operands, sizes, sz, idxs, budget, cache)
    (asz, bsz) = sizes
    length(asz) == 2 && 1 <= length(bsz) <= 2 && asz[2] == bsz[1] && asz[2] > 0 ||
        return nothing
    expected = length(bsz) == 1 ? (asz[1],) : (asz[1], bsz[2])
    sz == expected || return nothing
    # Share a 256-term budget across all reads and rounds in one generated function.
    # This keeps small products useful without quadratic growth for bound arrays.
    asz[2] <= budget[] || return nothing
    budget[] -= asz[2]
    terms = Any[]
    for j = 1:asz[2]
        a = _array_element(operands[1], [idxs[1], j], budget, cache)
        b = _array_element(
            operands[2],
            length(idxs) == 1 ? [j] : [j, idxs[2]],
            budget,
            cache,
        )
        (a === nothing || b === nothing) && return nothing
        push!(terms, a * b)
    end
    return foldl(+, terms)
end

# The constant integer indices of a read `getindex(A, i...)` of an array `A`, or `nothing`.
function _constant_read_indices(x::SymbolicT)
    iscall(x) && operation(x) === getindex || return nothing
    args = arguments(x)
    length(args) >= 2 || return nothing
    idxs = Int[]
    for i in Iterators.drop(args, 1)
        i = unwrap_const(i)
        i isa Integer || return nothing
        push!(idxs, Int(i))
    end
    return idxs
end

"""
    compute_array_reads(ir, expr, stmts)

Rewrite each constant-index read, reachable from the top-level expressions `stmts` of
`expr` (all in `ir`), of an array whose element can be computed from its operands' elements
(see `_computed_element`) into that computed element. Return the rewritten `expr` and its
top-level expressions (`expr` and `stmts` as they are if there is no such read). A computed
element keeps its scalar operands as they are, and one of them may itself contain such a
read (e.g. `((p - q)[1] * q)[2]`), so the rewrite repeats
until no read is left. Each round removes the reads it finds and adds only reads of
operands, which are smaller expressions, so it terminates.
"""
function compute_array_reads(ir::IRStructure, expr, stmts)
    budget = Ref(256)
    while true
        rules = _array_read_rules(ir, stmts, budget)
        isempty(rules) && return expr, stmts
        expr = SU.IRSubstituter{false}(ir, rules)(expr)
        stmts = SU.IRStructureSearchBuffer(ir, Set{SymbolicT}())
        SU.search_variables!(stmts, expr; is_atomic = Returns(true))
        for subexpr in stmts
            SU.populate_ir!(ir, subexpr)
        end
    end
end

# Each rewritable read reachable from `stmts`, mapped to its computed element.
function _array_read_rules(ir::IRStructure, stmts, budget)
    rules = Dict{SymbolicT,SymbolicT}()
    reachable = Int32[]
    visited = falses(length(ir))
    for top in stmts
        i = ir[top]
        visited[i] && continue
        SU.get_reachability!(reachable, ir, i; visited)
        visited[i] = true
        push!(reachable, i)
    end
    for i in reachable
        x = ir[i]
        value = _computed_read(x, budget)
        value === nothing && continue
        rules[x] = value isa SymbolicT ? value : SU.Const{VartypeT}(value)
    end
    return rules
end

# Reject unsupported broadcasts throughout the operand tree before duplicating any work.
# Scalar arguments can hide unsafe array reads, so visit them too, once per identity.
function _safe_read_broadcasts(x, visited = Base.IdSet{Any}())
    x in visited && return true
    push!(visited, x)
    iscall(x) || return true
    args = arguments(x)
    if operation(x) === broadcast
        g = unwrap_const(args[1])
        _safe_read_broadcast_function(g) || return false
        for operand in Iterators.drop(args, 1)
            value = unwrap_const(operand)
            (value isa Ref || value isa Tuple) && return false
        end
    end
    return all(a -> _safe_read_broadcasts(a, visited), args)
end

# The computed value of a constant-index read, or `nothing` for the original runtime read.
function _computed_read(x::SymbolicT, budget = Ref(256))
    idxs = _constant_read_indices(x)
    if idxs !== nothing
        array = arguments(x)[1]
        _safe_read_broadcasts(array) || return nothing
        sz = _one_based_size(SU.shape(array))
        (sz === nothing || isempty(sz)) && return nothing
        _in_bounds(idxs, sz) || return nothing
        return _computed_element(array, sz, idxs, budget)
    end
    return nothing
end

"""
    build_function_wrapper(sys::AbstractSystem, expr, args, opts::BuildFunctionWrapperOptions)

A wrapper around `build_function` which performs the necessary transformations for
code generation of all types of systems. `expr` is the expression returned from the
generated functions, and `args` is the `Vector{Any}` of arguments.

Options are supplied as a `BuildFunctionWrapperOptions`; see its docstring for the
available options. This is the primary method — the keyword-argument form of
`build_function_wrapper` is a backwards-compatibility shim that bundles its keywords into a
`BuildFunctionWrapperOptions` and calls this method.
"""
Base.@nospecializeinfer function build_function_wrapper(
        sys::AbstractSystem, @nospecialize(expr), args::Vector{Any},
        opts::BuildFunctionWrapperOptions
    )
    (;
        p_start, p_end, compress_args, non_standard_param_layout, u_arg, wrap_delays,
        histfn_symbolic, create_bindings, output_type, mkarray, wrap_mtkparameters,
        extra_assignments, n_param_buffers, chunk_size, chunk_eltype, require_chunking,
    ) = opts
    orig_args = args
    # Resolve the `sys`/`args`-dependent defaults (left as `nothing` when constructing the
    # options without a `sys` in scope). `length(args)` here is the original argument count,
    # before `wrap_delays` may insert the history-function argument below.
    p_end = p_end === nothing ? (is_time_dependent(sys) ? length(args) - 1 : length(args)) : p_end
    wrap_delays = wrap_delays === nothing ? is_dde(sys) : wrap_delays
    # `-1` is the "unset" sentinel used below (`pbuf_end`). Direct callers may leave
    # `n_param_buffers` as `nothing`; normalize it to the sentinel here.
    n_param_buffers = n_param_buffers === nothing ? -1 : n_param_buffers
    isscalar = !(expr isa AbstractArray || symbolic_type(expr) == ArraySymbolic())
    # Copy so the in-place mutations below (`insert!`, `deleteat!`, `setindex!`) do not
    # affect the caller's vector.
    args = copy(args)
    assignments = Assignment[]

    if u_arg != -1
        args[u_arg] isa AbstractVector ||
            throw(ArgumentError("argument at u_arg = $u_arg must be a Vector, got $(typeof(args[u_arg]))"))
    end

    u_argument_name = if u_arg == -1
        generated_argument_name
    else
        push!(assignments, Assignment(generated_argument_name(u_arg), :___mtkunknowns___))
        i -> i == u_arg ? :___mtkunknowns___ : generated_argument_name(i)
    end
    # turn delayed unknowns into calls to the history function
    if wrap_delays
        param_arg = is_split(sys) ? MTKPARAMETERS_ARG : generated_argument_name(p_start)
        delayfn_expr = STerm(
            Base.Fix1, SArgsT((histfn_symbolic, param_arg));
            type = SU.FnType{Tuple, Vector{Real}, Any}, shape = SU.Unknown(1)
        )
        for (i, var) in enumerate(unknowns(sys))
            Moshi.Match.@match var begin
                BSImpl.Term(; f) && if f isa SymbolicT end => begin
                    rhs = STerm(
                        ComposedFunction, SArgsT((Base.Fix2(getindex, i), delayfn_expr));
                        type = SU.FnType{Tuple, Real, Any}, shape = UnitRange{Int}[]
                    )
                    push!(assignments, Assignment(f, rhs))
                end
                _ => nothing
            end
        end

        # add extra argument
        insert!(args, p_start, histfn_symbolic)
        p_start += 1
        p_end += 1
    end

    ir_info = get_ir_info(sys)
    ir = get_irstructure(sys)
    pref = has_preface(sys) ? preface(sys) : nothing
    expr = ir_info.obs_subber(expr)
    expr = lower_codegen_record_arguments(ir, expr, args, extra_assignments, pref, ir_info.obs_subber)
    stmts = SU.IRStructureSearchBuffer(ir, Set{SymbolicT}())
    SU.search_variables!(stmts, expr; is_atomic = Returns(true))
    for subexpr in stmts
        SU.populate_ir!(ir, subexpr)
    end
    expr, stmts = compute_array_reads(ir, expr, stmts)

    # Automatic chunking: the stateless slice chunker, decided here from the reachable
    # statements, before any of the work below is done on the whole function. The chunked
    # in-place function requires that `out` does not alias any input.
    if chunk_size < 0 && !require_chunking && opts.codegen.iip_config == (true, true) &&
            !wrap_delays && !create_bindings && isempty(compress_args) &&
            isempty(extra_assignments) && pref === nothing &&
            all(==(identity), opts.codegen.wrap_code) && opts.codegen.outputidxs === nothing &&
            mkarray === nothing && _is_plain_array_type(output_type) &&
            _is_plain_array_type(opts.codegen.similarto)
        chunk_ranges = _chunk_ranges(ir, expr, chunk_size)
        if chunk_ranges !== nothing
            chunked = _build_chunked(sys, expr, orig_args, opts, chunk_ranges)
            chunked === nothing || return chunked
        end
    end

    # Explicitly requested chunking (a positive `chunk_size`, or `require_chunking`): the
    # shared-temporary chunker. Eligibility is decided here; partition only after the ordinary
    # wrapper and codegen transforms, so helpers share one emitted statement stream. Dense
    # `Array` outputs of any dimension (a Jacobian matrix, say) are supported: the planner
    # splits emitted statements, not the output.
    do_chunk = false
    # Only an in-place function writing an array output into a dense `Array` (or one written
    # entirely by its extra assignments) is a chunking target; it is what `require_chunking`
    # guarantees to partition, or else reports (the in-place right-hand side, Jacobian, time
    # gradient, W, observed and initialization residuals, SCC blocks). Any
    # other function (one built out-of-place only, one into a non-`Array` container such as an
    # `SVector`, or one with a scalar or tuple output) is a helper that stays whole without
    # error, as before explicit chunking was forwarded to it.
    if (chunk_size > 0 || require_chunking) && _is_chunk_target(expr, opts)
        threshold = chunk_size < 0 ? DEFAULT_CHUNK_THRESHOLD : chunk_size
        # Only a function above the threshold needs splitting; a smaller one stays whole,
        # also under `require_chunking`.
        if _chunk_ir_size(ir, expr, extra_assignments) > threshold
            can_chunk = (expr isa Union{AbstractVector{SymbolicT}, Array{SymbolicT}}) &&
                opts.codegen.iip_config == (true, true) && !wrap_delays &&
                !create_bindings && isempty(compress_args) && isempty(extra_assignments) &&
                pref === nothing && all(==(identity), opts.codegen.wrap_code) &&
                (opts.codegen.outputidxs === nothing ||
                    (opts.codegen.outputidxs isa AbstractVector{<:Integer} && length(opts.codegen.outputidxs) == length(expr))) &&
                mkarray === nothing
            require_chunking && !can_chunk && throw(ArgumentError(
                "require_chunking: an in-place function above the chunking threshold has an unsupported output form ($(typeof(expr))), indexing or code-generation options"))
            # With an inferred output container, only the in-place variant is partitioned
            # (see `_shared_chunk_codegen`); the out-of-place variant stays whole.
            do_chunk = can_chunk
        end
    end

    # Subset the `IRStructure` so that optimization passes run on the minimal set of
    # expressions
    ir = SU.subset_ir(ir, stmts)

    # We don't use `replace_node!` here to insert the observed, and instead prefer to
    # substitute as done above. The issue arises due to array variables passed scalarized
    # to the function. Consider a case where `p1` and `p2` are array parameters, `p1 => p2`
    # is a binding, and `p2` is passed scalarized to the function. Codegen for `Func` adds
    # `p2[1] => Symbol("...")` to `rewrites`, expecting that `SU.Code.codegen_ir!` checks
    # this and doesn't actually try to codegen the `getindex`. However, if an expression
    # has `p1[1]`, then `replace_node!(ir, p1, p2)` won't update this expression. As a result,
    # when codegen hits `p1[1]`, it won't use the replacement and codegen the `getindex`, which
    # generates `p2[1]`. `p2` unscalarized is not defined because `array_variable_assignments`
    # doesn't find it in the expression. Thus, where codegen should generate something like
    # `var"##cse#1234" = __mtk_arg_2[13]`, it will generate
    # ```julia
    # var"##cse#1234" = var"p2"
    # var"##cse#1235" = var"##cse#1234"[1]
    # ```

    required_arrvars = Set{SymbolicT}()
    search_buffer = SU.IRStructureSearchBuffer(ir, required_arrvars)
    SU.search_variables!(search_buffer, expr; is_atomic = find_arrvars_is_atomic, recurse = find_arrvars_recurse)

    # assignments for reconstructing scalarized array symbolics
    if non_standard_param_layout
        append!(assignments, array_variable_assignments(args...; filter_vars = required_arrvars, argument_name = u_argument_name))
    else
        # `n_param_buffers` marks the boundary between the `reorder_parameters` buffers and
        # any `cachesyms` the caller appended to the parameter slice (cachesyms are always a
        # suffix). When it is `-1` (unspecified) the whole slice is parameters (no cachesym
        # tail). The cache always stores the PARAM-ONLY decomposition (shared, propagated to
        # SCC subsystems); the per-call cachesym tail is decomposed fresh and merged below.
        pbuf_end = n_param_buffers == -1 ? p_end : (p_start + n_param_buffers - 1)
        cached = check_mutable_cache(sys, ParameterArrayAssignments, ParameterArrayAssignments, nothing)
        if cached isa ParameterArrayAssignments
            param_var_to_arridxs = cached.var_to_arridxs
        else
            param_var_to_arridxs = compute_array_variable_buffer_idxs(args[p_start:pbuf_end])
            store_to_mutable_cache!(sys, ParameterArrayAssignments, ParameterArrayAssignments(param_var_to_arridxs))
        end
        # Merge the cachesym tail, shifting its slice-relative buffer indices past the
        # parameter buffers. cachesyms are prior-SCC unknowns / CSE temporaries -- never array
        # parameters -- so their array-variable keyset is disjoint from the params'. The
        # merged dict is identical to decomposing the whole `args[p_start:p_end]` slice.
        if pbuf_end < p_end
            merged = copy(param_var_to_arridxs)
            tail = compute_array_variable_buffer_idxs(
                args[(pbuf_end + 1):p_end]; ignore_vars = keys(merged)
            )
            shift = pbuf_end - p_start + 1
            for (arrvar, idxs) in tail
                merged[arrvar] = [(i + shift, j) for (i, j) in idxs]
            end
            param_var_to_arridxs = merged
        end
        append!(
            assignments, array_variable_buffer_idxs_to_assignments(
                param_var_to_arridxs; buffer_offset = p_start - 1, filter_vars = required_arrvars
            )
        )
        other_assigns = array_variable_assignments(args...; ignore_vars = keys(param_var_to_arridxs), filter_vars = required_arrvars, argument_name = u_argument_name, ignore_arg_idxs = p_start:p_end)
        append!(assignments, other_assigns)
    end

    append!(assignments, extra_assignments)

    for (i, arg) in enumerate(args)
        # Make sure to use the proper names for arguments
        args[i] = if u_arg != -1 && i == u_arg
            DestructuredArgs(arg, MTKUNKNOWNS_ARG; create_bindings)
        elseif symbolic_type(arg) == NotSymbolic() && arg isa AbstractArray
            DestructuredArgs(arg, generated_argument_name(i); create_bindings)
        else
            arg
        end
    end

    # wrap into a single MTKParameters argument
    if is_split(sys) && wrap_mtkparameters
        if p_start > p_end
            # In case there are no parameter buffers, still insert an argument
            args = [args[1:(p_start - 1)]; MTKPARAMETERS_ARG; args[(p_end + 1):end]]
        else
            # cannot apply `create_bindings` here since it doesn't nest
            args = [args[1:(p_start - 1)]; DestructuredArgs(collect(args[p_start:p_end]), MTKPARAMETERS_ARG); args[(p_end + 1):end]]
        end
    end

    sort!(compress_args; by = first)
    reverse!(compress_args)
    for (i, range) in enumerate(compress_args)
        compressed = DestructuredArgs(args[range], Symbol(:__compressed, i))
        deleteat!(args, range)
        insert!(args, first(range), compressed)
    end

    # add preface assignments
    if pref !== nothing
        append!(assignments, pref)
    end

    wrap_code = opts.codegen.wrap_code .∘ wrap_assignments(false, assignments)

    # handling of `output_type` and `mkarray`. A `similarto` already present on
    # `opts.codegen` (set directly via `codegen_function_options` by callers such as
    # `generate_history`, bypassing the `output_type` wrapper option) takes precedence over
    # the `output_type`-derived value, matching the pre-`BuildFunctionWrapperOptions`
    # behaviour where such an explicit `similarto` was passed as a later keyword argument.
    similarto = opts.codegen.similarto
    if output_type === Tuple
        expr = MakeTuple(Tuple(expr))
    elseif mkarray === nothing
        similarto = similarto === nothing ? output_type : similarto
    else
        expr = mkarray(expr, output_type)
    end

    optimize = resolve_optimize_option(opts.codegen.optimize)
    # Write the wrapper-derived code-generation options (the composed `wrap_code`, the
    # `output_type`-derived `similarto`, and the resolved `optimize`) into the nested
    # `CodegenFunctionOptions`. `setproperties` overrides only these fields and preserves the
    # rest (`nanmath`, `checkbounds`, `iip_config`, ...), so `codegen_function` still sees a
    # single concrete `CodegenFunctionOptions` type and is compiled once.
    codegen_options = setproperties(opts.codegen, (; wrap_code, similarto, optimize))
    if do_chunk
        target = chunk_size < 0 ? DEFAULT_CHUNK_SIZE : chunk_size
        # With `require_chunking`, the chunker throws for a function it cannot bound (an
        # unsupported scope, or an opaque live interval over `chunk_size`); a function it returns
        # whole fits one chunk.
        return _shared_chunk_codegen(ir, expr, args, codegen_options, target, chunk_eltype, require_chunking)
    end
    return Symbolics.codegen_function(ir, expr, args, codegen_options)
end

resolve_optimize_option(x) = x
resolve_optimize_option(::Nothing) = nothing

"""
    $(TYPEDEF)

A wrapper around a generated in-place and out-of-place function. The type-parameter `P`
must be a `Tuple` type `Tuple{A, B, C}` where the first element `A` is the index of the
parameter object in the arguments, the second `B` is the expected number of arguments in
the out-of-place variant of the function, and the third `C` is a boolean indicating whether
the generated functions are for a split system. Encoding these as a `Tuple` type (rather
than a tuple value) allows dispatching on the individual elements. For scalar functions,
the inplace variant can be `nothing`.

For backward compatibility, `P` may also be provided as the old 3-tuple *value* form
`(A, B, C)`, which is converted to the `Tuple{A, B, C}` type form.
"""
struct GeneratedFunctionWrapper{P, O, I} <: Function
    f_oop::O
    f_iip::I
end

# Normalize the `P` type parameter to a `Tuple{...}` type. The old form passed a tuple
# *value* (e.g. `(2, 3, true)`); the new form is a `Tuple` *type* (e.g. `Tuple{2, 3, true}`).
_gfw_params_type(P::Tuple) = Tuple{P...}
_gfw_params_type(::Type{P}) where {P <: Tuple} = P

function GeneratedFunctionWrapper{P}(foop::O, fiip::I) where {P, O, I}
    return GeneratedFunctionWrapper{_gfw_params_type(P), O, I}(foop, fiip)
end

# Ordinary generated functions remain stateless. Chunked evaluators own scratch,
# so their wrappers must copy it rather than sharing a mutable evaluation buffer.
function Base.deepcopy_internal(gfw::GeneratedFunctionWrapper{P}, dict::IdDict) where {P}
    haskey(dict, gfw) && return dict[gfw]::GeneratedFunctionWrapper
    if gfw.f_oop isa SharedChunkFunction || gfw.f_iip isa SharedChunkFunction
        return dict[gfw] = GeneratedFunctionWrapper{P}(
            Base.deepcopy_internal(gfw.f_oop, dict), Base.deepcopy_internal(gfw.f_iip, dict))
    end
    return dict[gfw] = gfw
end

function GeneratedFunctionWrapper{P}(::Type{Val{true}}, foop, fiip; kwargs...) where {P}
    return :($(GeneratedFunctionWrapper{_gfw_params_type(P)})($foop, $fiip))
end

function GeneratedFunctionWrapper{P}(
        ::Type{Val{false}}, foop, fiip;
        compiler_options::CompilerOptions = CompilerOptions(), kws...
    ) where {P}
    return GeneratedFunctionWrapper{P}(
        eval_or_rgf(foop; compiler_options, kws...),
        eval_or_rgf(fiip; compiler_options, kws...)
    )
end

function (gfw::GeneratedFunctionWrapper{Tuple{PIdx, NArgs, Split}})(args::Vararg{Any, NArgs}) where {PIdx, NArgs, Split}
    if args[PIdx] isa SciMLBase.DespecializedParameters
        return SciMLBase.invoke_with_despecialized_parameters(
            gfw.f_oop, args, args[PIdx], Val(PIdx)
        )
    end
    # non-split systems just call it as-is
    Split || return gfw.f_oop(args...)
    if args[PIdx] isa Union{Tuple, MTKParameters} && !(args[PIdx] isa Tuple{Vararg{Number}})
        # for split systems, call it as-is if the parameter object is a tuple or MTKParameters
        # but not if it is a tuple of numbers
        return gfw.f_oop(args...)
    end
    # The user provided a single buffer/tuple for the parameter object, so wrap that
    # one in a tuple
    @set! args[PIdx] = (args[PIdx], nothing)
    return gfw.f_oop(args...)
end

function (gfw::GeneratedFunctionWrapper{Tuple{PIdx, NArgs, Split}})(args::Vararg{Any, N}) where {PIdx, NArgs, Split, N}
    # IIP case has one more argument
    if NArgs + 1 != N
        throw(MethodError(gfw, args))
    end
    if args[PIdx + 1] isa SciMLBase.DespecializedParameters
        return SciMLBase.invoke_with_despecialized_parameters(
            gfw.f_iip, args, args[PIdx + 1], Val(PIdx + 1)
        )
    end
    Split || return gfw.f_iip(args...)
    if args[PIdx + 1] isa Union{Tuple, MTKParameters} && !(args[PIdx + 1] isa Tuple{Vararg{Number}})
        return gfw.f_iip(args...)
    end
    @set! args[PIdx + 1] = (args[PIdx + 1], nothing)
    return gfw.f_iip(args...)
end

function SciMLBase.numargs(::GeneratedFunctionWrapper{Tuple{P, N, S}}) where {P, N, S}
    return (N, N + 1)
end

"""
    $(TYPEDSIGNATURES)

Optionally compile a method and optionally wrap it in a `GeneratedFunctionWrapper` on the
basis of `expression` `wrap_gfw`, both of type `Union{Type{Val{true}}, Type{Val{false}}}`.
`gfw_args` is the first type parameter of `GeneratedFunctionWrapper`. `f` is a tuple of
function expressions of the form `(oop, iip)` or a single out-of-place function expression.

# Keyword Arguments

- `compiler_options`: A [`CompilerOptions`](@ref) controlling LLVM optimization level,
  compilation mode, and type inference for the generated function.

All other keyword arguments are forwarded to `eval_or_rgf`.
"""
function maybe_compile_function(
        expression, wrap_gfw::Type{Val{true}},
        gfw_args::Tuple{Int, Int, Bool}, f::NTuple{2, Expr};
        compiler_options::CompilerOptions = CompilerOptions(), kwargs...
    )
    return GeneratedFunctionWrapper{gfw_args}(expression, f...; compiler_options, kwargs...)
end

function maybe_compile_function(
        expression::Type{Val{false}}, wrap_gfw::Type{Val{false}},
        gfw_args::Tuple{Int, Int, Bool}, f::NTuple{2, Expr};
        compiler_options::CompilerOptions = CompilerOptions(), kwargs...
    )
    return eval_or_rgf.(f; compiler_options, kwargs...)
end

function maybe_compile_function(
        expression::Type{Val{true}}, wrap_gfw::Type{Val{false}},
        gfw_args::Tuple{Int, Int, Bool}, f::Union{Expr, NTuple{2, Expr}};
        compiler_options::CompilerOptions = CompilerOptions(), kwargs...
    )
    return f
end

function maybe_compile_function(
        expression, wrap_gfw::Type{Val{true}},
        gfw_args::Tuple{Int, Int, Bool}, f::Expr;
        compiler_options::CompilerOptions = CompilerOptions(), kwargs...
    )
    return GeneratedFunctionWrapper{gfw_args}(expression, f, nothing; compiler_options, kwargs...)
end

function maybe_compile_function(
        expression::Type{Val{false}}, wrap_gfw::Type{Val{false}},
        gfw_args::Tuple{Int, Int, Bool}, f::Expr;
        compiler_options::CompilerOptions = CompilerOptions(), kwargs...
    )
    return eval_or_rgf(f; compiler_options, kwargs...)
end
