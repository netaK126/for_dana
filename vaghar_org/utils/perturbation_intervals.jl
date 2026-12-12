# The bound-propagation passes: the perturbation-difference interval constraints (including the exact (T-I)
# treatment of translation/rotation), the difference zonotope between N_pre and N, the Zonotope Bound
# Tightening pass, and the Conditional Triangle's input bounds.

# ── helpers ──────────────────────────────────────────────────────────────

function interval_matrix_vector_multiplication(w_h_low, w_h_high, I_z_prev_min, I_z_prev_max)
    n = size(w_h_low, 1)
    m = size(w_h_low, 2)
    result_min = zeros(n)
    result_max = zeros(n)
    for i in 1:n
        min_val = 0.0
        max_val = 0.0
        for j in 1:m
            prod1 = w_h_low[i, j] * I_z_prev_min[j]
            prod2 = w_h_low[i, j] * I_z_prev_max[j]
            prod3 = w_h_high[i, j] * I_z_prev_min[j]
            prod4 = w_h_high[i, j] * I_z_prev_max[j]
            min_val += minimum([prod1, prod2, prod3, prod4])
            max_val += maximum([prod1, prod2, prod3, prod4])
        end
        result_min[i] = min_val
        result_max[i] = max_val
    end
    return result_min, result_max
end

# Interval arithmetic through a convolution layer: given per-entry ranges for the filter and the input, return per-entry ranges for the output.
function interval_conv2d_bounds(F_low::Array{Float64,4}, F_high::Array{Float64,4},
                                x_low::Array{Float64,4}, x_high::Array{Float64,4},
                                bias::Vector{Float64}, stride::Int, padding)
    (batch, in_h, in_w, in_ch) = size(x_low)
    (fh, fw, _, out_ch) = size(F_low)

    ((out_h, out_w), (fh_off, fw_off)) = compute_output_parameters(in_h, in_w, fh, fw, stride, padding)

    result_min = zeros(Float64, batch, out_h, out_w, out_ch)
    result_max = zeros(Float64, batch, out_h, out_w, out_ch)

    for b_idx in 1:batch
        for oh in 1:out_h
            for ow in 1:out_w
                for oc in 1:out_ch
                    lo = bias[oc]
                    hi = bias[oc]
                    for fhi in 1:fh
                        for fwi in 1:fw
                            for ic in 1:in_ch
                                x_row = (oh - 1) * stride + fhi - fh_off
                                x_col = (ow - 1) * stride + fwi - fw_off
                                if x_row >= 1 && x_row <= in_h && x_col >= 1 && x_col <= in_w
                                    xl = x_low[b_idx, x_row, x_col, ic]
                                    xh = x_high[b_idx, x_row, x_col, ic]
                                    fl = F_low[fhi, fwi, ic, oc]
                                    fhv = F_high[fhi, fwi, ic, oc]
                                    p1 = fl * xl; p2 = fl * xh
                                    p3 = fhv * xl; p4 = fhv * xh
                                    lo += min(p1, p2, p3, p4)
                                    hi += max(p1, p2, p3, p4)
                                end
                            end
                        end
                    end
                    result_min[b_idx, oh, ow, oc] = lo
                    result_max[b_idx, oh, ow, oc] = hi
                end
            end
        end
    end
    return result_min, result_max
end

"""
    ensure_1d(x)

Flatten a multi-dimensional array to 1D for constraint addition.
Variables in JuMP are stored flat; interval arrays must match.
"""
function ensure_1d(x)
    ndims(x) > 1 ? vec(x) : x
end

# Read a neuron's index (the name's last number) out of its MIP variable name, for indexing into the bound arrays.
function extract_neuron_index(var_name::String)
    # The neuron index is the last integer after the last underscore
    last_under = findlast('_', var_name)
    return parse(Int, var_name[last_under+1:end])
end

# Add the perturbation-difference interval constraints (perturbed copy within [clean copy + lo, clean copy + up]), only for neurons that have a variable in BOTH copies — the encoder may have fixed a neuron in one copy but not the other.
function add_matched_interval_constraints!(m, av, vec_a, vec_b, I_up_flat, I_down_flat)
    # Build neuron_index → av_index maps for both copies
    map_a = Dict{Int,Int}()
    for idx in vec_a
        ni = extract_neuron_index(JuMP.name(av[idx]))
        map_a[ni] = idx
    end
    map_b = Dict{Int,Int}()
    for idx in vec_b
        ni = extract_neuron_index(JuMP.name(av[idx]))
        map_b[ni] = idx
    end

    # Find common neurons and add constraints
    common = sort(collect(intersect(keys(map_a), keys(map_b))))
    count = 0
    for ni in common
        @constraint(m, av[map_b[ni]] <= av[map_a[ni]] + I_up_flat[ni])
        @constraint(m, av[map_b[ni]] >= av[map_a[ni]] + I_down_flat[ni])
        count += 2
    end
    return count
end



# Translation/rotation as an exact linear map: the perturbation moves pixels by a fixed map T, so x' - x = (T-I)x,
# which is composed through the network's first layers and evaluated exactly over the input domain — tighter
# perturbation-difference intervals than a per-pixel envelope, with delta unchanged.

# (T-I) for translation: covered dst +1 at src, -1 at dst; padded dst -1 at dst. Exact transcription of the encoder.
function geometric_diff_map_translation(sd, sr, w, h, k)
    n = w*h*k; res = w*h
    channel_offsets = (k == 3) ? (0, res, 2*res) : (0,)
    S = zeros(Float64, n, n); covered = falses(n)
    for i2 = 1:w, i1 = 1:h
        di1 = i1 + sd; di2 = i2 + sr
        if 1 <= di1 <= h && 1 <= di2 <= w
            for off in channel_offsets
                src = off + i1 + h*(i2-1); dst = off + di1 + h*(di2-1)
                S[dst, src] += 1.0; S[dst, dst] -= 1.0; covered[dst] = true
            end
        end
    end
    for dst in 1:n; if !covered[dst]; S[dst, dst] = -1.0; end; end
    return S
end

# (T-I) for rotation: accumulate the 4 bilinear weights at the 4 neighbours, then subtract identity.
# The same spatial map applies to every channel (block-diagonal over k), matching the encoder, which
# pins all k channels of mapped and zero-padded pixels alike.
function geometric_diff_map_rotation(angle, w, h, k)
    n = w*h*k; res = w*h; center = [w/2, h/2]
    channel_offsets = (k == 3) ? (0, res, 2*res) : (0,)
    T = zeros(Float64, n, n)
    for i = 1:h, j = 1:w
        j_c = j - center[1]; i_c = i - center[2]
        j_r = j_c*cos(angle*pi/180) - i_c*sin(angle*pi/180) + center[1]
        i_r = j_c*sin(angle*pi/180) + i_c*cos(angle*pi/180) + center[2]
        if floor(Int,j_r)>=1 && ceil(Int,j_r)<=w && floor(Int,i_r)>=1 && ceil(Int,i_r)<=h
            di = i_r-floor(i_r); dj = j_r-floor(j_r)
            fi=floor(Int,i_r); ci=ceil(Int,i_r); fj=floor(Int,j_r); cj=ceil(Int,j_r)
            for off in channel_offsets
                dst = off + i + (j-1)*h
                T[dst, off+fi+(fj-1)*h] += (1-di)*(1-dj);  T[dst, off+ci+(fj-1)*h] += (di)*(1-dj)
                T[dst, off+fi+(cj-1)*h] += (1-di)*(dj);    T[dst, off+ci+(cj-1)*h] += (di)*(dj)
            end
        end
    end
    for dst in 1:n; T[dst, dst] -= 1.0; end
    return T
end

# Push one (T-I) column through the affine prefix (the layers before the first ReLU) WITHOUT biases:
# biases cancel in the difference N(x') - N(x), so the diff map is the prefix's linear part alone.
# Conv2d reuses interval_conv2d_bounds with a degenerate interval (low == high == col), which is an
# exact convolution; Linear is a bias-free matvec; Flatten is the layer's own numeric forward.
function _geometric_prefix_linear_part(prefix, col)
    x = col
    for l in prefix
        t = string(typeof(l))
        if occursin("Flatten", t)
            x = x |> l
        elseif occursin("Linear", t)
            x = Float64.(transpose(l.matrix)) * x
        elseif occursin("Conv", t)
            F = Float64.(l.filter)
            zero_bias = zeros(Float64, length(l.bias))
            x4 = ndims(x) == 4 ? x : reshape(x, 1, :, 1, 1)
            lo, _ = interval_conv2d_bounds(F, F, x4, x4, zero_bias, l.stride, l.padding)
            x = lo
        else
            error("geometric_interval_diff_bounds: unsupported prefix layer $(t) (Flatten/Linear/Conv2d only)")
        end
    end
    return x
end

# Does this relocation map move each pixel to at most one destination, and draw each destination
# from at most one source? Then every reachable x' coordinate is free in its own range, the pinned
# input box is already the exact reachable set, and folding the map cannot tighten anything — it
# would only cost two forward passes per input coordinate. Measured on 28x28: translation IS such a
# permutation (at most 1 nonzero per row and per column), rotation is NOT (bilinear interpolation
# gives up to 4 sources per destination, with one source feeding 5), and there the fold is exactly
# what keeps those shared sources correlated.
function _is_partial_permutation(T)
    for r in axes(T, 1)
        count(!iszero, view(T, r, :)) <= 1 || return false
    end
    for c in axes(T, 2)
        count(!iszero, view(T, :, c)) <= 1 || return false
    end
    return true
end

# The affine prefix's accumulated bias: its own numeric forward pass on a zero input, since every
# linear part vanishes there. _geometric_prefix_linear_part drops biases on purpose (they cancel in
# a difference); whoever needs them back — the folded-map pre-pass, which also reconstructs N_pre's
# pre-activation — gets them here, exactly once.
function _prefix_bias_total(prefix, input_shape)
    x = zeros(Float64, input_shape)
    for l in prefix
        x = x |> l
    end
    return x
end

# Can the relocation map be folded into this network's affine prefix? The fold hands the layer loop
# a FLAT zonotope at the first ReLU, and the loop can only carry that forward while everything from
# there on is already 1-D. Two branches break it otherwise:
#   * Conv2d propagates the interval state ONLY and leaves center/gens at the previous layer's
#     size, so the next ReLU reads a stale zonotope (on MNIST conv1: 486 neurons vs 54).
#   * Flatten skips its permutation once the state is flat, so every bound after it lands on the
#     wrong neuron.
# Both desynchronise the zonotope from the network — the first loudly, the second silently — so
# fold only when neither layer type remains. True for fully-connected nets; false for every conv
# net, which falls back to the pinned input box, the same bounds source as before the fold existed.
function _fold_is_safe(nn, first_relu::Int)
    for l in nn.layers[first_relu:end]
        t = string(typeof(l))
        (occursin("Conv", t) || occursin("Flatten", t)) && return false
    end
    return true
end

# Push a relocation map through an affine prefix and return the zonotope of A(Tx) over the input
# box, bias-free. Writing x_i = mid_i + rad_i·η_i with η_i ∈ [-1,1] and g_i = A(T[:,i]):
#     center[j] = Σ_i g_i[j]·mid_i,      gens[j, i] = g_i[j]·rad_i
#
# ONE GENERATOR COLUMN PER INPUT PIXEL. Summing the columns into an interval and re-diagonalizing
# would give the identical range at this layer and then make every neuron independent, so a later
# layer combining two neurons driven by the same pixel could no longer see them cancel. Both the
# difference pass (which calls this once per network and subtracts) and the absolute pass (which
# calls it once) go through here, so that construction exists in exactly one place.
#
# Also returns the interval hull of A(Tx), which callers that track a quantity as an interval
# rather than a zonotope (N_pre's own pre-activation) use instead.
function _folded_prefix_zonotope(prefix, input_map, lo_flat, hi_flat, in_shape)
    nout = length(vec(_prefix_bias_total(prefix, in_shape)))
    nin  = size(input_map, 2)
    center = zeros(Float64, nout)
    gens   = zeros(Float64, nout, nin)
    hull_up = zeros(Float64, nout)
    hull_dn = zeros(Float64, nout)
    for i in 1:nin
        col = reshape(Float64.(input_map[:, i]), in_shape)
        g_i = vec(_geometric_prefix_linear_part(prefix, col))
        mid_i = (lo_flat[i] + hi_flat[i]) / 2
        rad_i = (hi_flat[i] - lo_flat[i]) / 2
        center     .+= g_i .* mid_i
        gens[:, i] .= g_i .* rad_i
        hull_up .+= max.(g_i .* lo_flat[i], g_i .* hi_flat[i])
        hull_dn .+= min.(g_i .* lo_flat[i], g_i .* hi_flat[i])
    end
    return (center, gens, hull_up, hull_dn)
end

# Perturbation-difference intervals [d_down, d_up] at every ReLU layer, for translation/rotation.
function geometric_interval_diff_bounds(nn, TmI, input_shape)
    relu_up = Array{Float64}[]; relu_dn = Array{Float64}[]
    # Up to the first ReLU the difference N(x') - N(x) is the exact linear map A(T-I)x.
    first_relu = findfirst(l -> occursin("ReLU", string(typeof(l))), nn.layers)
    first_relu === nothing && return relu_up, relu_dn
    # A = the network's layers before the first ReLU.
    prefix = nn.layers[1:first_relu-1]

    diff_up = nothing; diff_dn = nothing
    # Bound A(T-I)x exactly over the [0,1] image domain: push each column of (T-I) through A; positive entries add to the upper bound, negative to the lower.
    for i in 1:size(TmI, 2)
        out = _geometric_prefix_linear_part(prefix, reshape(Float64.(TmI[:, i]), input_shape))
        if diff_up === nothing
            diff_up = max.(0.0, out); diff_dn = min.(0.0, out)
        else
            diff_up .+= max.(0.0, out); diff_dn .+= min.(0.0, out)
        end
    end

    # First ReLU: record the PRE-activation diff bounds, then clip for propagation.
    push!(relu_up, copy(diff_up)); push!(relu_dn, copy(diff_dn))
    diff_up = max.(0.0, diff_up); diff_dn = .- max.(0.0, .- diff_dn)

    # Past the first ReLU the difference is no longer linear: propagate the intervals through the remaining layers (biases cancel in a difference).
    for l in nn.layers[first_relu+1:end]
        t = string(typeof(l))
        if occursin("Flatten", t)
            if ndims(diff_up) > 1
                diff_up = diff_up |> l; diff_dn = diff_dn |> l
            end
        elseif occursin("Linear", t)
            W = Float64.(transpose(l.matrix))
            diff_dn, diff_up = interval_matrix_vector_multiplication(W, W, diff_dn, diff_up)
        elseif occursin("Conv", t)
            F = Float64.(l.filter)
            zero_bias = zeros(Float64, length(l.bias))
            up4 = ndims(diff_up) == 4 ? diff_up : reshape(diff_up, 1, :, 1, 1)
            dn4 = ndims(diff_dn) == 4 ? diff_dn : reshape(diff_dn, 1, :, 1, 1)
            diff_dn, diff_up = interval_conv2d_bounds(F, F, dn4, up4, zero_bias, l.stride, l.padding)
        elseif occursin("ReLU", t)
            push!(relu_up, copy(diff_up)); push!(relu_dn, copy(diff_dn))
            diff_up = max.(0.0, diff_up); diff_dn = .- max.(0.0, .- diff_dn)
        else
            error("geometric_interval_diff_bounds: unsupported layer $(t) (Flatten/Linear/Conv2d/ReLU only)")
        end
    end
    return relu_up, relu_dn
end

# The perturbed copy's input region: where x' = P(x, e) can actually live. The clean copy ranges
# over the whole input box; the perturbed copy does not, because several encoders pin part of x'
# to 0 (the occluded window; the rows/columns translation shifts in; every pixel rotation does not
# map onto). pinned_x0_indices already returns exactly those coordinates, so the seed box is the
# input box with them collapsed to [0, 0] — by construction a superset of the reachable x', which
# is what keeps the resulting bounds sound.
#
# Returns (lo, hi, T, differs):
#   lo, hi  — the seed box, shaped like the input tensor
#   T       — the relocation matrix for translation/rotation (x' = T x), else nothing. Folding it
#             into the first layer keeps the correlations a box representation would discard:
#             rotation interpolates, so one source pixel feeds several destinations.
#   differs — false when the perturbed region equals the clean one (linf, brightness, contrast,
#             patch), so the caller can skip the second pass entirely instead of recomputing an
#             identical answer.
function perturbed_input_seed(perturbation::AbstractString, perturbation_size, in_shape, w::Int, h::Int, k::Int)
    # Start from the SAME box the clean pass seeds from. source_b_seed_box mirrors the encoder's
    # own v_in/v_x0 variable bounds, which is not always the raw input domain: it is the domain for
    # linf/max/brightness but a hard [0,1] for contrast/occ/patch/translation/rotation, whose
    # encoders bound their variables to [0,1] regardless. Seeding from input_domain_shaped instead
    # would put the perturbed region OUTSIDE the clean one on a net whose domain is not [0,1] (the
    # internet_nets_benchmarks path), and both the safety intersection in the absolute pass and
    # abs_bounds_for's fallback to the clean pair assume perturbed ⊆ clean. Taking the base from
    # here makes "the perturbed seed is the clean seed with the pinned coordinates zeroed" true by
    # construction.
    lo, hi = source_b_seed_box(perturbation, in_shape)
    lo = copy(Float64.(lo)); hi = copy(Float64.(hi))

    pinned = pinned_x0_indices(perturbation, perturbation_size, w, h, k)
    for idx in pinned
        (idx >= 1 && idx <= length(lo)) || continue
        lo[idx] = 0.0
        hi[idx] = 0.0
    end

    T = nothing
    if perturbation == "translation"
        TmI = geometric_diff_map_translation(Int(perturbation_size[1]), Int(perturbation_size[2]), w, h, k)
        T = TmI + Matrix{Float64}(I, size(TmI, 1), size(TmI, 2))
    elseif perturbation == "rotation"
        TmI = geometric_diff_map_rotation(perturbation_size[1], w, h, k)
        T = TmI + Matrix{Float64}(I, size(TmI, 1), size(TmI, 2))
    end
    # Only fold a map that actually creates correlations; for a permutation the pinned box below
    # is already exact, so folding would cost 2n forward passes to reach the identical answer.
    if T !== nothing && _is_partial_permutation(T)
        T = nothing
    end

    differs = !isempty(pinned)
    return (lo, hi, (differs ? T : nothing), differs)
end

# Couple clean vs perturbed post-ReLU x_rect from the per-ReLU PRE-activation diff bounds (post-ReLU relaxation
# [min(0,dn), max(0,up)]). Mirrors the coupling perturbed_interval_constraints adds in the plain path.
function add_geometric_coupling(m, nn, clean_prefix, pert_prefix, relu_up, relu_dn)
    av = JuMP.all_variables(m); layer_cnt = 0; constraints_added = 0
    for l in nn.layers
        if occursin("ReLU", string(typeof(l)))
            layer_cnt += 1
            (layer_cnt <= length(relu_up)) || continue
            post_up = max.(0.0, relu_up[layer_cnt]); post_dn = .- max.(0.0, .- relu_dn[layer_cnt])
            vec_clean = Int[]; vec_pert = Int[]
            for nidx in eachindex(av)
                nm = JuMP.name(av[nidx])
                if occursin(clean_prefix*"x_rect_layerCount"*string(layer_cnt)*"_", nm); push!(vec_clean, nidx)
                elseif occursin(pert_prefix*"x_rect_layerCount"*string(layer_cnt)*"_", nm); push!(vec_pert, nidx) end
            end
            if !isempty(vec_clean) && !isempty(vec_pert)
                constraints_added += add_matched_interval_constraints!(m, av, vec_clean, vec_pert,
                                                                       ensure_1d(post_up), ensure_1d(post_dn))
            end
        end
    end
    println("  geometric-interval coupling: $constraints_added constraints ($(clean_prefix)/$(pert_prefix))")
    return constraints_added
end


function perturbed_interval_constraints(m, nn, clean_prefix, pert_prefix)
    global geometric_intervals, geometric_diff_map, geometric_input_shape
    if geometric_intervals && geometric_diff_map !== nothing
        gup, gdn = geometric_interval_diff_bounds(nn, geometric_diff_map, geometric_input_shape)
        return add_geometric_coupling(m, nn, clean_prefix, pert_prefix, gup, gdn)
    end
    return perturbed_interval_constraints_plain(m, nn, clean_prefix, pert_prefix)
end

function perturbed_interval_constraints_plain(m, nn, clean_prefix, pert_prefix)
    global I_pert_prev_up
    global I_pert_prev_down

    av = JuMP.all_variables(m)
    layer_cnt = 0
    constraints_added = 0

    # Local copy of I_pert for propagation
    I_pert_up_local   = copy(I_pert_prev_up)
    I_pert_down_local = copy(I_pert_prev_down)

    for (layer_idx, l) in enumerate(nn.layers)
        if occursin("Flatten", string(typeof(l)))
            if ndims(I_pert_up_local) > 1
                I_pert_up_local   = I_pert_up_local |> l
                I_pert_down_local = I_pert_down_local |> l
            end

        elseif occursin("Linear", string(typeof(l)))
            # W = W1^T (same network for both clean and perturbed)
            W = Float64.(transpose(l.matrix))

            # Δz_{m,k} = Σ w_{m,k,k'} · Δa_{m-1,k'}
            # Since weights are fixed: interval_mul(W, W, I_down, I_up)
            r_min, r_max = interval_matrix_vector_multiplication(W, W, I_pert_down_local, I_pert_up_local)
            I_pert_down_local = r_min
            I_pert_up_local   = r_max

        elseif occursin("Conv", string(typeof(l)))
            F = Float64.(l.filter)
            zero_bias = zeros(Float64, length(l.bias))

            I_up_4d   = ndims(I_pert_up_local) == 4 ? I_pert_up_local : reshape(I_pert_up_local, 1, :, 1, 1)
            I_down_4d = ndims(I_pert_down_local) == 4 ? I_pert_down_local : reshape(I_pert_down_local, 1, :, 1, 1)

            r_min, r_max = interval_conv2d_bounds(F, F, I_down_4d, I_up_4d, zero_bias, l.stride, l.padding)
            I_pert_down_local = r_min
            I_pert_up_local   = r_max

        elseif occursin("ReLU", string(typeof(l)))
            layer_cnt += 1

            # ReLU relaxation on difference:
            # σ(z+Δ) - σ(z) ∈ [min(0, Δ_down), max(0, Δ_up)]
            I_pert_up_local   = max.(0.0, I_pert_up_local)
            I_pert_down_local = .- max.(0.0, .- I_pert_down_local)

            # Find clean x_rect variables by name
            vec_clean = []
            for n in eachindex(av)
                if occursin(clean_prefix * "x_rect" * "_" * "layerCount" * string(layer_cnt) * "_", JuMP.name(av[n]))
                    append!(vec_clean, n)
                end
            end

            # Find perturbed x_rect variables by name
            vec_pert = []
            for n in eachindex(av)
                if occursin(pert_prefix * "x_rect" * "_" * "layerCount" * string(layer_cnt) * "_", JuMP.name(av[n]))
                    append!(vec_pert, n)
                end
            end

            if length(vec_clean) > 0 && length(vec_pert) > 0
                I_up_flat   = ensure_1d(I_pert_up_local)
                I_down_flat = ensure_1d(I_pert_down_local)
                constraints_added += add_matched_interval_constraints!(
                    m, av, vec_clean, vec_pert, I_up_flat, I_down_flat)
            end
        end
    end

    return constraints_added
end


# ═══════════════════════════════════════════════════════════════════════════
# compute_diff_and_comp_bounds  (restored from 44a56ff93~1)
#
# Plain interval-arithmetic diff-bound propagation — the pre-zonotope method,
# selected by --arithmetic_transfer_bounds true. Analytically propagates, per
# ReLU layer:
#   • diff bounds   [l_diff, u_diff]  =  z_n2_org - z_n1_org
#   • pert bounds   [l_pert, u_pert]  =  z_n2_pert - z_n2_org
#   • comp bounds   [l_comp, u_comp]  =  l_diff+l_pert, u_diff+u_pert
#   • N1 pre-activation bounds        =  bounds on zˆ_n1 before ReLU
#
# saved_n1_preact: pass the deserialized (up, down) tuple of an existing
# n1_preact_bounds*.bin to REUSE the saved Ln1/Un1 instead of recomputing
# them — they are mode-independent (pure interval arithmetic in both modes)
# and depend only on the N1 model + input domain. The prefix up to the first
# ReLU is still computed and validated against the file, so a stale file
# (wrong model / domain) errors out instead of poisoning the diff bounds.
#
# Results are stored in the SAME globals compute_diff_bounds_zonotope fills
# (see help_functions.jl), so Phase 2 consumes either method's bounds
# transparently.
# ═══════════════════════════════════════════════════════════════════════════
function compute_diff_and_comp_bounds(nn1, nn2, I_pert_up_init, I_pert_down_init;
                                      saved_n1_preact::Union{Nothing,Tuple}=nothing)
    # ── Activation conditional-triangle relaxation (n2_org) ──────────────────
    # diff bounds: z_n2_org - z_n1_org, used with a_n1_org + N1 preact bounds
    global relu_diff_up_bounds_clean, relu_diff_down_bounds_clean
    global n1_preact_up_bounds_clean, n1_preact_down_bounds_clean
    # ── Perturbation conditional-triangle relaxation (n2_pert) ───────────────
    # composed bounds: (z_n2_pert - z_n1_org) = diff + pert
    global relu_comp_up_bounds, relu_comp_down_bounds

    relu_diff_up_bounds_clean   = Array{Float64}[]
    relu_diff_down_bounds_clean = Array{Float64}[]
    n1_preact_up_bounds_clean   = Array{Float64}[]
    n1_preact_down_bounds_clean = Array{Float64}[]
    relu_comp_up_bounds   = Array{Float64}[]
    relu_comp_down_bounds = Array{Float64}[]

    # Ln1/Un1 reuse state (see the header comment)
    reuse_preact   = saved_n1_preact !== nothing
    saved_pre_up   = reuse_preact ? saved_n1_preact[1] : nothing
    saved_pre_down = reuse_preact ? saved_n1_preact[2] : nothing
    relu_idx = 0

    # Running interval state (4D for CNNs, flattened to 1D at Flatten layer)
    diff_up   = zeros(Float64, size(I_pert_up_init))   # z_n2_org - z_n1_org
    diff_down = zeros(Float64, size(I_pert_down_init))
    pert_up   = copy(Float64.(I_pert_up_init))          # z_n2_pert - z_n2_org
    pert_down = copy(Float64.(I_pert_down_init))

    # N1 post-activation bounds, initialised to the input domain ([0,1] for the
    # image nets, the per-coordinate box under --internet_nets_benchmarks)
    n1_act_down, n1_act_up = input_domain_shaped(size(I_pert_up_init))

    # Will be set at each Linear layer, read at the following ReLU layer
    n1_pre_up_cur   = Float64[]
    n1_pre_down_cur = Float64[]

    # Track post-ReLU diff bounds (kept for symmetry with the zonotope pass)
    last_relu_diff_up   = zeros(Float64, size(diff_up))
    last_relu_diff_down = zeros(Float64, size(diff_down))

    for (layer_idx, l) in enumerate(nn1.layers)
        l2 = nn2.layers[layer_idx]

        if occursin("Flatten", string(typeof(l)))
            if ndims(diff_up) > 1
                diff_up   = vec(diff_up   |> l)
                diff_down = vec(diff_down |> l)
                pert_up   = vec(pert_up   |> l)
                pert_down = vec(pert_down |> l)
                n1_act_up   = vec(n1_act_up   |> l)
                n1_act_down = vec(n1_act_down |> l)
            end

        elseif occursin("Linear", string(typeof(l)))
            W1 = Float64.(transpose(l.matrix))
            W2 = Float64.(transpose(l2.matrix))
            b1 = Float64.(l.bias)
            b2 = Float64.(l2.bias)
            ΔW = W2 - W1
            Δb = b2 - b1

            # diff:  ΔW·z_n1 + W2·diff_prev + Δb  (paper eq. 3)
            r1_min, r1_max = interval_matrix_vector_multiplication(
                ΔW, ΔW, n1_act_down, n1_act_up)
            r2_min, r2_max = interval_matrix_vector_multiplication(
                W2, W2, diff_down, diff_up)
            diff_down = r1_min .+ r2_min .+ Δb
            diff_up   = r1_max .+ r2_max .+ Δb

            # pert:  W2·pert_prev  (bias cancels in the difference)
            rp_min, rp_max = interval_matrix_vector_multiplication(
                W2, W2, pert_down, pert_up)
            pert_down = rp_min
            pert_up   = rp_max

            # N1 pre-activation bounds (before ReLU). With reuse, only the
            # prefix up to the first ReLU is computed — it validates the saved
            # file against the current model at the first ReLU below.
            if !reuse_preact || relu_idx == 0
                rn_min, rn_max = interval_matrix_vector_multiplication(
                    W1, W1, n1_act_down, n1_act_up)
                n1_pre_up_cur   = rn_max .+ b1
                n1_pre_down_cur = rn_min .+ b1
            end

        elseif occursin("Conv", string(typeof(l)))
            F1 = Float64.(l.filter);  F2 = Float64.(l2.filter)
            b1 = Float64.(l.bias);    b2 = Float64.(l2.bias)
            ΔF = F2 - F1;             Δb = b2 - b1
            zero_bias = zeros(Float64, length(b1))

            # Ensure 4D shape for conv operation
            n1_4d_down  = ndims(n1_act_down) == 4 ? n1_act_down : reshape(n1_act_down, 1, :, 1, 1)
            n1_4d_up    = ndims(n1_act_up)   == 4 ? n1_act_up   : reshape(n1_act_up,   1, :, 1, 1)
            diff_4d_down = ndims(diff_down)  == 4 ? diff_down   : reshape(diff_down,   1, :, 1, 1)
            diff_4d_up   = ndims(diff_up)    == 4 ? diff_up     : reshape(diff_up,     1, :, 1, 1)
            pert_4d_down = ndims(pert_down)  == 4 ? pert_down   : reshape(pert_down,   1, :, 1, 1)
            pert_4d_up   = ndims(pert_up)    == 4 ? pert_up     : reshape(pert_up,     1, :, 1, 1)

            # diff = ΔF·a_n1 + F2·diff_prev + Δb
            r1_min, r1_max = interval_conv2d_bounds(ΔF, ΔF, n1_4d_down, n1_4d_up, zero_bias, l.stride, l.padding)
            r2_min, r2_max = interval_conv2d_bounds(F2, F2, diff_4d_down, diff_4d_up, zero_bias, l.stride, l.padding)
            diff_down = r1_min .+ r2_min
            diff_up   = r1_max .+ r2_max
            # Broadcast Δb into the spatial dimensions (4th dim = out_channels)
            for oc in 1:length(Δb)
                diff_down[:, :, :, oc] .+= Δb[oc]
                diff_up[:, :, :, oc]   .+= Δb[oc]
            end

            # pert = F2·pert_prev
            rp_min, rp_max = interval_conv2d_bounds(F2, F2, pert_4d_down, pert_4d_up, zero_bias, l.stride, l.padding)
            pert_down = rp_min
            pert_up   = rp_max

            # N1 preact bounds (F1·a_n1 + b1, bias handled inside
            # interval_conv2d_bounds); same reuse prefix rule as the Linear branch.
            if !reuse_preact || relu_idx == 0
                rn_min, rn_max = interval_conv2d_bounds(F1, F1, n1_4d_down, n1_4d_up, Float64.(b1), l.stride, l.padding)
                n1_pre_up_cur   = rn_max
                n1_pre_down_cur = rn_min
            end

        elseif occursin("ReLU", string(typeof(l)))
            relu_idx += 1
            if reuse_preact
                relu_idx <= length(saved_pre_up) ||
                    error("compute_diff_and_comp_bounds: saved n1_preact bounds cover " *
                          "$(length(saved_pre_up)) ReLU layers but the network has more — " *
                          "stale n1_preact_bounds file? Delete it and re-run.")
                if relu_idx == 1
                    # Stale-file guard: the first ReLU's preact was recomputed
                    # above from the current model — it must match the file.
                    ok = size(Float64.(saved_pre_up[1])) == size(n1_pre_up_cur) &&
                         all(isapprox.(Float64.(saved_pre_up[1]),   n1_pre_up_cur;   atol=1e-8, rtol=1e-8)) &&
                         all(isapprox.(Float64.(saved_pre_down[1]), n1_pre_down_cur; atol=1e-8, rtol=1e-8))
                    ok || error("compute_diff_and_comp_bounds: saved n1_preact bounds do not match " *
                                "the current N1 model / input domain — stale file. Delete it (or " *
                                "re-run zonotope Phase 1) and retry.")
                end
                n1_pre_up_cur   = Float64.(saved_pre_up[relu_idx])
                n1_pre_down_cur = Float64.(saved_pre_down[relu_idx])
                size(n1_pre_up_cur) == size(diff_up) ||
                    error("compute_diff_and_comp_bounds: saved n1_preact bounds shape mismatch " *
                          "at ReLU $relu_idx — stale n1_preact_bounds file?")
            end
            # ── Activation conditional-triangle relaxation (n2_org) ──────────
            # diff bounds: z_n2_org - z_n1_org (pre-activation, before clipping)
            # N1 preact bounds: used to form conditional intervals in core_ops.jl
            push!(relu_diff_up_bounds_clean,   copy(diff_up))
            push!(relu_diff_down_bounds_clean, copy(diff_down))
            push!(n1_preact_up_bounds_clean,   copy(n1_pre_up_cur))
            push!(n1_preact_down_bounds_clean, copy(n1_pre_down_cur))

            # ── Perturbation conditional-triangle relaxation (n2_pert) ───────
            # composed bounds: z_n2_pert - z_n1_org = diff + pert (pre-activation)
            push!(relu_comp_up_bounds,   diff_up   .+ pert_up)
            push!(relu_comp_down_bounds, diff_down .+ pert_down)

            # Clip intervals through ReLU: tighter per-neuron clipping using
            # N1/N2 preact stability (same rule as the zonotope pass's
            # interval branch)
            for i in eachindex(diff_up)
                l_n1 = n1_pre_down_cur[i]
                u_n1 = n1_pre_up_cur[i]
                l_n2 = l_n1 + diff_down[i]
                u_n2 = u_n1 + diff_up[i]

                if l_n1 >= 0 && l_n2 >= 0
                    # both active: post-ReLU diff = pre-ReLU diff, keep as-is
                elseif u_n1 <= 0 && u_n2 <= 0
                    # both inactive: post-ReLU diff = 0
                    diff_up[i] = 0.0
                    diff_down[i] = 0.0
                else
                    # mixed: use conservative non-expansive clipping
                    diff_up[i] = max(0.0, diff_up[i])
                    diff_down[i] = -max(0.0, -diff_down[i])
                end
            end
            pert_up   = max.(0.0, pert_up)
            pert_down = .- max.(0.0, .- pert_down)

            # N1 post-activation bounds
            n1_act_up   = max.(0.0, n1_pre_up_cur)
            n1_act_down = max.(0.0, n1_pre_down_cur)

            # Save post-ReLU diff bounds (overwritten each ReLU; last one survives)
            last_relu_diff_up   = copy(diff_up)
            last_relu_diff_down = copy(diff_down)
        end
    end

    println("compute_diff_and_comp_bounds: output-layer diff bounds width = $(maximum(vec(Float64.(diff_up)) .- vec(Float64.(diff_down))))")
    println("compute_diff_and_comp_bounds: populated $(length(relu_diff_up_bounds_clean)) ReLU layers" *
            (reuse_preact ? " (Ln1/Un1 reused from saved n1_preact bounds)" : ""))
end


# ── Zonotope-based diff bound propagation ──────────────────────────────
# Computes the diff bounds with a zonotope (affine
# arithmetic) for the diff propagation through FC layers. Zonotope activates
# at Flatten (conv layers are propagated with interval arithmetic).
#
# A zonotope represents each neuron as: z_i = c_i + Σ_j g_{i,j} * ε_j
# where ε_j ∈ [-1,1]. Bounds: z_i ∈ [c_i - Σ|g_{i,j}|, c_i + Σ|g_{i,j}|].
# Linear layers preserve correlations: W*z has generators W*G.
# ReLU: stable neurons pass through; split neurons use DeepZ relaxation.
#
# Run once per COPY (see perturbed_input_seed):
#   target=:clean  fills relu_diff_*_bounds_clean, seeded from the clean input box, and is the
#                  only pass that writes n1_preact_* (Source A consumes the clean-domain version).
#   target=:pert   fills relu_diff_*_bounds_pert, seeded from the perturbed copy's input region.
#   input_map = T  the perturbed copy's input is x' = T x (translation/rotation). T is folded into
#                  the affine prefix so the first-layer drift is the exact (W2-W1)*T*x over the
#                  seed box, not the interval hull of T x. Same device as the W_1(T-I) treatment
#                  of the perturbation-difference interval.
function compute_diff_bounds_zonotope(nn1, nn2, I_pert_up_init, I_pert_down_init;
                                      seed_lo=nothing, seed_hi=nothing,
                                      input_map=nothing, target::Symbol=:clean)
    global relu_diff_up_bounds_clean, relu_diff_down_bounds_clean
    global relu_diff_up_bounds_pert,  relu_diff_down_bounds_pert
    global n1_preact_up_bounds_clean, n1_preact_down_bounds_clean
    global n1_preact_up_bounds_pert,  n1_preact_down_bounds_pert

    (target == :clean || target == :pert) ||
        error("compute_diff_bounds_zonotope: target must be :clean or :pert, got $target")

    out_diff_up   = Array{Float64}[]
    out_diff_down = Array{Float64}[]
    out_pre_up    = Array{Float64}[]
    out_pre_down  = Array{Float64}[]

    # Interval state (used for conv layers, pert, n1_act)
    diff_up   = zeros(Float64, size(I_pert_up_init))
    diff_down = zeros(Float64, size(I_pert_down_init))
    pert_up   = copy(Float64.(I_pert_up_init))
    pert_down = copy(Float64.(I_pert_down_init))
    # The input region this copy actually ranges over: the whole input box for the clean copy,
    # the perturbed copy's own (possibly partly pinned) region when a seed is supplied.
    n1_act_down, n1_act_up = (seed_lo === nothing) ?
        input_domain_shaped(size(I_pert_up_init)) :
        (copy(Float64.(seed_lo)), copy(Float64.(seed_hi)))
    n1_pre_up_cur   = Float64[]
    n1_pre_down_cur = Float64[]

    # Zonotope state for diff (activated at Flatten or first Linear on 1D input,
    # conv layers use interval arithmetic)
    zono_active = false
    diff_center = Float64[]
    diff_gens = Matrix{Float64}(undef, 0, 0)

    last_relu_diff_up   = zeros(Float64, size(diff_up))
    last_relu_diff_down = zeros(Float64, size(diff_down))

    # ── Folded relocation map: handle the affine prefix exactly, then resume the loop at the first
    # ReLU. Up to there the drift is ΔA(Tx) + Δb, a linear function of x, so pushing each column of
    # T through both prefixes and splitting it by sign bounds it exactly over the seed box — no
    # interval hull of Tx in between. _geometric_prefix_linear_part is bias-free by design (biases
    # cancel in a difference), so the biases are added back once, explicitly, below.
    start_layer = 1
    if input_map !== nothing
        fr = findfirst(l -> occursin("ReLU", string(typeof(l))), nn1.layers)
        fr === nothing &&
            error("compute_diff_bounds_zonotope: input_map given but the network has no ReLU layer")
        if !_fold_is_safe(nn1, fr)
            println("  Zonotope: relocation map NOT folded — a Conv2d or Flatten follows the " *
                    "first ReLU and the folded flat zonotope cannot be carried through it. " *
                    "Falling back to the pinned input box, which is sound and still tightens.")
            input_map = nothing
        end
    end
    if input_map !== nothing
        first_relu = findfirst(l -> occursin("ReLU", string(typeof(l))), nn1.layers)
        in_shape = size(I_pert_up_init)
        prefix1 = nn1.layers[1:first_relu-1]
        prefix2 = nn2.layers[1:first_relu-1]
        # The free variable under a folded map is x, NOT x': the expression being bounded is
        # ΔA(Tx) = Σ_i (ΔA·T[:,i]) · x_i, so each column is weighted by x_i's range, which is the
        # CLEAN input box. T already carries the pinning (its columns for coordinates x' cannot
        # reach are zero), so weighting by the pinned seed box instead would double-count it.
        # seed_lo/seed_hi describe x' and are deliberately unused on this path.
        dom_lo, dom_hi = input_domain_shaped(in_shape)
        lo_flat = vec(Float64.(dom_lo))
        hi_flat = vec(Float64.(dom_hi))

        # The drift's zonotope is the difference of the two networks' folded prefixes — same noise
        # symbols (the input pixels), so subtracting the centers and the generator matrices is
        # exact and keeps every correlation. N_pre's own pre-activation stays an interval, since
        # the unfolded path tracks n1_act as one too.
        b1 = vec(_prefix_bias_total(prefix1, in_shape))
        b2 = vec(_prefix_bias_total(prefix2, in_shape))
        (c1, g1, a_up, a_dn) = _folded_prefix_zonotope(prefix1, input_map, lo_flat, hi_flat, in_shape)
        (c2, g2, _, _)       = _folded_prefix_zonotope(prefix2, input_map, lo_flat, hi_flat, in_shape)
        diff_center = (c2 .- c1) .+ (b2 .- b1)
        diff_gens   = g2 .- g1
        n1_pre_up_cur   = a_up .+ b1
        n1_pre_down_cur = a_dn .+ b1

        # Read the interval off the zonotope, so the two representations can never disagree, and
        # bring the (unused) pert state to the right shape for the shared ReLU branch below.
        n = length(diff_center)
        abs_sum   = vec(sum(abs.(diff_gens), dims = 2))
        diff_up   = diff_center .+ abs_sum
        diff_down = diff_center .- abs_sum
        zono_active = true
        pert_up   = zeros(Float64, n)
        pert_down = zeros(Float64, n)
        n1_act_up   = copy(n1_pre_up_cur)
        n1_act_down = copy(n1_pre_down_cur)
        start_layer = first_relu
        println("  Zonotope: relocation map folded into the affine prefix " *
                "($(size(input_map, 2)) columns pushed); resuming at ReLU layer $first_relu")
    end

    for layer_idx in start_layer:length(nn1.layers)
        l  = nn1.layers[layer_idx]
        l2 = nn2.layers[layer_idx]

        if occursin("Flatten", string(typeof(l)))
            if ndims(diff_up) > 1
                diff_up   = vec(diff_up |> l)
                diff_down = vec(diff_down |> l)
                pert_up   = vec(pert_up |> l)
                pert_down = vec(pert_down |> l)
                n1_act_up   = vec(n1_act_up |> l)
                n1_act_down = vec(n1_act_down |> l)
            end
            # Convert diff intervals to zonotope (the zonotope always starts
            # here — conv layers upstream are propagated with intervals)
            n = length(diff_up)
            diff_center = (diff_up .+ diff_down) ./ 2
            diff_radius = (diff_up .- diff_down) ./ 2
            diff_gens = diagm(diff_radius)
            zono_active = true
            println("  Zonotope: activated at Flatten, $n dims, $n initial generators")

        elseif occursin("Linear", string(typeof(l)))
            W1 = Float64.(transpose(l.matrix))
            W2 = Float64.(transpose(l2.matrix))
            b1 = Float64.(l.bias)
            b2 = Float64.(l2.bias)
            ΔW = W2 - W1
            Δb = b2 - b1

            if !zono_active && ndims(diff_up) == 1
                # FC layer before any Flatten (pure FC network): activate zonotope
                n = length(diff_up)
                diff_center = (diff_up .+ diff_down) ./ 2
                diff_radius = (diff_up .- diff_down) ./ 2
                diff_gens = diagm(diff_radius)
                zono_active = true
                println("  Zonotope: activated at Linear (FC network), $n dims")
            end

            if zono_active
                # Zonotope propagation: diff = ΔW * a_n1 + W2 * diff_prev + Δb
                n1_center = (n1_act_up .+ n1_act_down) ./ 2
                n1_radius = (n1_act_up .- n1_act_down) ./ 2

                new_center = W2 * diff_center .+ ΔW * n1_center .+ Δb

                # Correlated part: preserve existing generators
                new_gens_corr = W2 * diff_gens
                # Independent part: ΔW * n1_radius (new generators from n1 intervals)
                new_gens_indep = ΔW * diagm(n1_radius)
                diff_gens = hcat(new_gens_corr, new_gens_indep)
                diff_center = new_center
                # Update interval bounds from zonotope
                abs_sum = vec(sum(abs.(diff_gens), dims=2))
                diff_up   = diff_center .+ abs_sum
                diff_down = diff_center .- abs_sum
            else
                # Interval propagation for conv layers
                r1_min, r1_max = interval_matrix_vector_multiplication(ΔW, ΔW, n1_act_down, n1_act_up)
                r2_min, r2_max = interval_matrix_vector_multiplication(W2, W2, diff_down, diff_up)
                diff_down = r1_min .+ r2_min .+ Δb
                diff_up   = r1_max .+ r2_max .+ Δb
            end

            # Pert always interval
            rp_min, rp_max = interval_matrix_vector_multiplication(W2, W2, pert_down, pert_up)
            pert_down = rp_min
            pert_up   = rp_max

            # N1 preact bounds
            rn_min, rn_max = interval_matrix_vector_multiplication(W1, W1, n1_act_down, n1_act_up)
            n1_pre_up_cur   = rn_max .+ b1
            n1_pre_down_cur = rn_min .+ b1

        elseif occursin("Conv", string(typeof(l)))
            F1 = Float64.(l.filter);  F2 = Float64.(l2.filter)
            b1 = Float64.(l.bias);    b2 = Float64.(l2.bias)
            ΔF = F2 - F1;             Δb = b2 - b1
            zero_bias = zeros(Float64, length(b1))

            n1_4d_down  = ndims(n1_act_down) == 4 ? n1_act_down : reshape(n1_act_down, 1, :, 1, 1)
            n1_4d_up    = ndims(n1_act_up)   == 4 ? n1_act_up   : reshape(n1_act_up,   1, :, 1, 1)
            pert_4d_down = ndims(pert_down)  == 4 ? pert_down   : reshape(pert_down,   1, :, 1, 1)
            pert_4d_up   = ndims(pert_up)    == 4 ? pert_up     : reshape(pert_up,     1, :, 1, 1)

                # Interval arithmetic for conv layers (original path)
                diff_4d_down = ndims(diff_down) == 4 ? diff_down : reshape(diff_down, 1, :, 1, 1)
                diff_4d_up   = ndims(diff_up)   == 4 ? diff_up   : reshape(diff_up,   1, :, 1, 1)

                r1_min, r1_max = interval_conv2d_bounds(ΔF, ΔF, n1_4d_down, n1_4d_up, zero_bias, l.stride, l.padding)
                r2_min, r2_max = interval_conv2d_bounds(F2, F2, diff_4d_down, diff_4d_up, zero_bias, l.stride, l.padding)
                diff_down = r1_min .+ r2_min
                diff_up   = r1_max .+ r2_max
                for oc in 1:length(Δb)
                    diff_down[:, :, :, oc] .+= Δb[oc]
                    diff_up[:, :, :, oc]   .+= Δb[oc]
                end

            # Pert and N1 preact always use interval arithmetic
            rp_min, rp_max = interval_conv2d_bounds(F2, F2, pert_4d_down, pert_4d_up, zero_bias, l.stride, l.padding)
            pert_down = rp_min
            pert_up   = rp_max

            rn_min, rn_max = interval_conv2d_bounds(F1, F1, n1_4d_down, n1_4d_up, Float64.(b1), l.stride, l.padding)
            n1_pre_up_cur   = rn_max
            n1_pre_down_cur = rn_min

        elseif occursin("ReLU", string(typeof(l)))
            # Store pre-ReLU bounds (same as the retired interval pass)
            push!(out_diff_up,   copy(diff_up))
            push!(out_diff_down, copy(diff_down))
            push!(out_pre_up,    copy(n1_pre_up_cur))
            push!(out_pre_down,  copy(n1_pre_down_cur))

            if zono_active
                n = length(diff_center)

                new_gen_cols = Vector{Float64}[]

                for i in 1:n
                    l_d = diff_down[i]
                    u_d = diff_up[i]

                    # N1/N2 pre-activation bounds for the stability-aware clipping
                    l_n1 = n1_pre_down_cur[i]
                    u_n1 = n1_pre_up_cur[i]
                    l_n2 = l_n1 + diff_down[i]
                    u_n2 = u_n1 + diff_up[i]

                    if l_n1 >= 0 && l_n2 >= 0
                        # Both active: diff passes through
                        continue
                    elseif u_n1 <= 0 && u_n2 <= 0
                        # Both inactive: diff = 0
                        diff_center[i] = 0.0
                        diff_gens[i, :] .= 0.0
                        continue
                    end

                    # Mixed case: at least one copy is split, so the two ReLUs do
                    # not cancel and the post-ReLU difference is NOT the ReLU of
                    # the pre-ReLU difference. ReLU is monotone and 1-Lipschitz,
                    # so the post-ReLU difference lies between 0 and the pre-ReLU
                    # difference; bounding each copy on its own gives a second
                    # range, and the two intersect.
                    lo = max(min(0.0, l_d), max(0.0, l_n2) - max(0.0, u_n1))
                    hi = min(max(0.0, u_d), max(0.0, u_n2) - max(0.0, l_n1))
                    # The range carries no generator correlations, so this neuron
                    # drops its share of the existing generators and takes one
                    # fresh independent generator instead.
                    diff_center[i] = (lo + hi) / 2
                    diff_gens[i, :] .= 0.0
                    new_col = zeros(n)
                    new_col[i] = (hi - lo) / 2
                    push!(new_gen_cols, new_col)
                end

                # Add new generator columns
                if !isempty(new_gen_cols)
                    new_gens_matrix = hcat(new_gen_cols...)
                    diff_gens = hcat(diff_gens, new_gens_matrix)
                end

                # Update interval bounds from zonotope
                abs_sum = vec(sum(abs.(diff_gens), dims=2))
                diff_up   = diff_center .+ abs_sum
                diff_down = diff_center .- abs_sum
                println("  Zonotope ReLU: $(size(diff_gens, 2)) generators, max diff width = $(maximum(diff_up .- diff_down))")
            else
                # Interval clipping (same as the retired interval pass),
                # stability-aware per neuron
                for i in eachindex(diff_up)
                    l_n1 = n1_pre_down_cur[i]
                    u_n1 = n1_pre_up_cur[i]
                    l_n2 = l_n1 + diff_down[i]
                    u_n2 = u_n1 + diff_up[i]
                    if l_n1 >= 0 && l_n2 >= 0
                        # pass
                    elseif u_n1 <= 0 && u_n2 <= 0
                        diff_up[i] = 0.0
                        diff_down[i] = 0.0
                    else
                        diff_up[i] = max(0.0, diff_up[i])
                        diff_down[i] = -max(0.0, -diff_down[i])
                    end
                end
            end

            pert_up   = max.(0.0, pert_up)
            pert_down = .- max.(0.0, .- pert_down)
            n1_act_up   = max.(0.0, n1_pre_up_cur)
            n1_act_down = max.(0.0, n1_pre_down_cur)

            last_relu_diff_up   = copy(diff_up)
            last_relu_diff_down = copy(diff_down)
        end
    end

    tag = (target == :clean) ? "clean copy" : "perturbed copy"
    println("compute_diff_bounds_zonotope [$tag]: output-layer diff bounds width = $(maximum(vec(Float64.(diff_up)) .- vec(Float64.(diff_down))))")
    if zono_active
        println("  Final zonotope: $(size(diff_gens, 2)) generators")
    end

    # Hand BOTH results to the copy this pass was run for. N_pre's pre-activation bounds are per
    # copy for the same reason the difference bounds are — each pass computed them over its own
    # input region — and Source A pairs the two together, copy by copy.
    if target == :clean
        relu_diff_up_bounds_clean   = out_diff_up
        relu_diff_down_bounds_clean = out_diff_down
        n1_preact_up_bounds_clean   = out_pre_up
        n1_preact_down_bounds_clean = out_pre_down
    else
        # A length mismatch would silently shift every downstream relu_layer_idx lookup onto the
        # neighbouring layer, so refuse the result instead of storing it.
        if length(out_diff_up) != length(relu_diff_up_bounds_clean)
            error("compute_diff_bounds_zonotope: perturbed pass produced $(length(out_diff_up)) " *
                  "ReLU layers but the clean pass produced $(length(relu_diff_up_bounds_clean)); " *
                  "the two passes must agree layer for layer")
        end
        relu_diff_up_bounds_pert   = out_diff_up
        relu_diff_down_bounds_pert = out_diff_down
        n1_preact_up_bounds_pert   = out_pre_up
        n1_preact_down_bounds_pert = out_pre_down
    end

    println("compute_diff_bounds_zonotope [$tag]: populated $(length(out_diff_up)) ReLU layers")
end

# Zonotope Bound Tightening for BOTH copies: one pass over the clean input box, one over the
# perturbed copy's own region. The second is skipped when the two regions coincide (linf,
# brightness, contrast, patch), and then both copies read the clean bounds — the behaviour from
# before the split. Used by every call site: standard-mode boost, advstd phase 1 and phase 2.
function compute_abs_bounds_both_copies(nn, perturbation, perturbation_size, w::Int, h::Int, k::Int;
                                        use_n1_tighten::Bool = true, label::String = "Zonotope")
    clear_n2_abs_bounds()
    in_shape = (1, w, h, k)
    seed_lo, seed_hi = source_b_seed_box(perturbation, in_shape)
    compute_n2_bounds_zonotope_with_n1_tighten(nn, seed_lo, seed_hi;
                                               use_n1_tighten = use_n1_tighten, target = :clean)
    p_lo, p_hi, geo_map, differs =
        perturbed_input_seed(perturbation, perturbation_size, in_shape, w, h, k)
    if differs
        compute_n2_bounds_zonotope_with_n1_tighten(nn, p_lo, p_hi;
                                                   use_n1_tighten = use_n1_tighten,
                                                   input_map = geo_map, target = :pert)
    else
        println("$label: perturbed input region equals the clean one ($perturbation) — " *
                "one value zonotope covers both copies")
    end
end

# The input box shared by both network copies, mirroring the encoder's JuMP variable
# bounds in perturbation_models.jl: every perturbation type bounds v_x0 to the input
# domain (linf/max/brightness are box-aware for the internet-nets benchmarks; the
# rest hard-code [0,1]). Returned shaped like the input tensor.
function source_b_seed_box(perturbation::AbstractString, in_shape)
    n = prod(in_shape)
    if perturbation in ("linf", "max", "brightness")
        lo, hi = input_domain_flat(n)
    elseif perturbation in ("contrast", "occ", "patch", "translation", "rotation")
        lo, hi = zeros(Float64, n), ones(Float64, n)
    else
        # A new perturbation type must be added here explicitly, with a seed box
        # matching its encoder's v_in/v_x0 variable bounds — a silent [0,1]
        # default would be unsound if the encoder allows out-of-domain inputs.
        error("source_b_seed_box: unknown perturbation type \"$perturbation\"")
    end
    return reshape(lo, in_shape), reshape(hi, in_shape)
end

# The input perturbation-difference interval of $x^p_k - x_k$, as the perturbation's own encoder
# computed it (I_pert_prev_*, filled by get_model): $[-\ep,\ep]$ under an additive perturbation,
# the patched or occluded pixels alone under patch and occ, and $(T-I)x$'s range under a geometric
# perturbation. Shaped like the input tensor; the additive encoders store one value per channel for
# multi-channel inputs, which is broadcast back over that channel's pixels.
function encoder_input_diff_box(perturbation::AbstractString, w::Int, h::Int, k::Int)
    global I_pert_prev_up, I_pert_prev_down
    shape = (1, w, h, k)

    # "max" encodes one copy (its :v_in_p is :v_in), so the difference is zero.
    if perturbation == "max"
        return zeros(Float64, shape), zeros(Float64, shape)
    end

    (isempty(I_pert_prev_up) || isempty(I_pert_prev_down)) &&
        error("encoder_input_diff_box: I_pert_prev_* is empty — call this after get_model")

    up, dn = I_pert_prev_up, I_pert_prev_down
    if size(up) == shape && size(dn) == shape
        return Float64.(up), Float64.(dn)
    end
    if length(up) == k && length(dn) == k
        U = Array{Float64}(undef, shape)
        D = Array{Float64}(undef, shape)
        for ch in 1:k
            U[1, :, :, ch] .= Float64(up[ch])
            D[1, :, :, ch] .= Float64(dn[ch])
        end
        return U, D
    end
    # An unexpected shape means the encoder and this pass disagree on the input.
    error("encoder_input_diff_box: I_pert_prev_* has shape $(size(up)), expected $(shape)")
end

# Zonotope Bound Tightening: propagate a zonotope through the network over the input
# domain, and record each neuron's pre-activation bounds (into n2_abs_*_bounds, which
# the encoder intersects into every ReLU's [l, u]). The perturbed input is bounded to
# the same domain by every encoder, so one pass covers both copies exactly. In
# transfer, at every ReLU layer the zonotope's bounds are first intersected with
# N_pre's pre-activation bounds shifted by the difference bounds, so each downstream
# layer starts tighter. Both steps over-approximate the network's true values, so
# adding these bounds to the MIP preserves the optimum.
function compute_n2_bounds_zonotope_with_n1_tighten(nn2, seed_lo, seed_hi;
                                                    use_n1_tighten::Bool=true,
                                                    input_map=nothing,
                                                    target::Symbol=:clean)
    global n2_abs_up_bounds_clean, n2_abs_down_bounds_clean
    global n2_abs_up_bounds_pert,  n2_abs_down_bounds_pert

    (target == :clean || target == :pert) ||
        error("compute_n2_bounds_zonotope_with_n1_tighten: target must be :clean or :pert, got $target")
    # The copy this pass is for, in the encoder's own vocabulary, so Source A can ask the
    # per-copy accessors for the matching quantities.
    version = (target == :clean) ? "org" : "perturbation"
    tag     = (target == :clean) ? "clean copy" : "perturbed copy"

    out_up = Array{Float64}[]
    out_dn = Array{Float64}[]

    # Source A's two inputs, both taken for THIS copy: N_pre's pre-activation bounds over this
    # copy's input region, and this copy's difference zonotope. Before the pass was split it had
    # to use the envelope of both copies' difference bounds, since its output reached both.
    (n1_pre_up_arr, n1_pre_dn_arr) = n1_preact_for(version)
    (diff_up_arr,   diff_dn_arr)   = diff_bounds_for(version)

    # The N_pre intersection runs only when N_pre's bounds are actually loaded (transfer) AND use_n1_tighten allows it;
    # otherwise — without transfer, or under the zono_npre ablation — the pass is the plain zonotope, which is sound on its own.
    source_a_available = use_n1_tighten &&
        !isempty(n1_pre_up_arr) && !isempty(diff_up_arr)
    if !use_n1_tighten
        println("compute_n2_bounds_zonotope_with_n1_tighten [$tag]: N_pre tightening DISABLED (--adv_std_zono_npre=false); absolute N2 zonotope only")
    end
    if source_a_available && length(n1_pre_up_arr) != length(diff_up_arr)
        println("compute_n2_bounds_zonotope_with_n1_tighten [$tag]: n1_preact and relu_diff layer counts differ ($(length(n1_pre_up_arr)) vs $(length(diff_up_arr))), skipping Source A intersect (Source B = absolute zonotope only)")
        source_a_available = false
    end
    if !source_a_available
        println("compute_n2_bounds_zonotope_with_n1_tighten [$tag]: Source A absent — propagating absolute zonotope only (standard-mode nn1 boost path)")
    end

    # Seed this copy's input zonotope from its own region: source_b_seed_box for the clean copy,
    # the pinned box from perturbed_input_seed for the perturbed one. The perturbed region is a
    # subset of the clean box, which is what makes the split sound and never looser.

    # Running state
    zono_active = false               # zonotope representation is currently active
    center = Float64[]                # flat center vector when zono_active
    gens   = Matrix{Float64}(undef, 0, 0)   # (n_inputs × n_gens)

    # Interval state for pre-zonotope conv/flatten propagation (matches the
    # convention used by compute_diff_bounds_zonotope)
    abs_up   = Float64.(seed_hi)
    abs_down = Float64.(seed_lo)

    # ── Folded relocation map (rotation): the perturbed copy's input is x' = T x, so the affine
    # prefix computes A(Tx) — a linear function of x. Handle it exactly here with one generator
    # column per input pixel, then resume the loop at the first ReLU. Biases come back once, from
    # _prefix_bias_total, since _folded_prefix_zonotope is bias-free.
    start_layer = 1
    if input_map !== nothing
        fr = findfirst(l -> occursin("ReLU", string(typeof(l))), nn2.layers)
        fr === nothing &&
            error("compute_n2_bounds_zonotope_with_n1_tighten: input_map given but the network has no ReLU layer")
        if !_fold_is_safe(nn2, fr)
            println("  Zonotope [$tag]: relocation map NOT folded — a Conv2d or Flatten follows " *
                    "the first ReLU and the folded flat zonotope cannot be carried through it. " *
                    "Falling back to the pinned input box, which is sound and still tightens.")
            input_map = nothing
        end
    end
    if input_map !== nothing
        first_relu = findfirst(l -> occursin("ReLU", string(typeof(l))), nn2.layers)
        in_shape = size(seed_hi)
        prefix   = nn2.layers[1:first_relu-1]
        # The free variable under a folded map is x over the CLEAN box, not x': T already carries
        # the pinning, so seed_lo/seed_hi are deliberately unused on this path.
        dom_lo, dom_hi = input_domain_shaped(in_shape)
        (center, gens, _, _) =
            _folded_prefix_zonotope(prefix, input_map, vec(Float64.(dom_lo)), vec(Float64.(dom_hi)), in_shape)
        center    .+= vec(_prefix_bias_total(prefix, in_shape))
        zono_active = true
        abs_sum   = vec(sum(abs.(gens), dims = 2))
        abs_up    = center .+ abs_sum
        abs_down  = center .- abs_sum
        start_layer = first_relu
        println("  Zonotope [$tag]: relocation map folded into the affine prefix " *
                "($(size(input_map, 2)) columns pushed); resuming at ReLU layer $first_relu")
    end

    relu_layer_idx = 0
    for layer_idx in start_layer:length(nn2.layers)
        l2 = nn2.layers[layer_idx]
        layer_type = string(typeof(l2))

        if occursin("Flatten", layer_type)
            if ndims(abs_up) > 1
                abs_up   = vec(abs_up   |> l2)
                abs_down = vec(abs_down |> l2)
            end
        elseif occursin("Linear", layer_type)
            W2 = Float64.(transpose(l2.matrix))
            b2 = Float64.(l2.bias)

            if !zono_active
                # Activate zonotope: convert current interval state to a zono.
                n = length(abs_up)
                c0 = (abs_up .+ abs_down) ./ 2
                r0 = (abs_up .- abs_down) ./ 2
                center = c0
                gens   = diagm(r0)
                zono_active = true
            end
            center = W2 * center .+ b2
            gens   = W2 * gens
            abs_sum = vec(sum(abs.(gens), dims=2))
            abs_up   = center .+ abs_sum
            abs_down = center .- abs_sum

        elseif occursin("Conv", layer_type)
            F2 = Float64.(l2.filter)
            b2 = Float64.(l2.bias)

                # Interval conv — keep interval state only, zonotope stays off
                in4_up   = ndims(abs_up)   == 4 ? abs_up   : reshape(abs_up,   1, :, 1, 1)
                in4_down = ndims(abs_down) == 4 ? abs_down : reshape(abs_down, 1, :, 1, 1)
                zero_bias = zeros(Float64, length(b2))
                rmin, rmax = interval_conv2d_bounds(F2, F2, in4_down, in4_up, zero_bias, l2.stride, l2.padding)
                abs_down = rmin
                abs_up   = rmax
                for oc in 1:length(b2)
                    abs_down[:, :, :, oc] .+= b2[oc]
                    abs_up[:, :, :, oc]   .+= b2[oc]
                end

        elseif occursin("ReLU", layer_type)
            relu_layer_idx += 1

            # 1. Get current pre-activation scalar hull (flat)
            if zono_active
                abs_sum = vec(sum(abs.(gens), dims=2))
                u_hull  = center .+ abs_sum
                l_hull  = center .- abs_sum
            else
                u_hull = vec(Float64.(abs_up))
                l_hull = vec(Float64.(abs_down))
            end

            # Intersect with N_pre's pre-activation bounds shifted by the difference
            # bounds (Source A) — only when loaded AND enabled: gating on
            # source_a_available is what makes --adv_std_zono_npre=false actually
            # ablate the N_pre contribution (it used to be a no-op here).
            if source_a_available && relu_layer_idx <= length(n1_pre_up_arr)
                # Both terms belong to THIS copy: N_pre's pre-activation over this copy's input
                # region, shifted by this copy's difference zonotope. The pass now runs once per
                # copy, so the envelope the joint version needed is gone.
                n1_up   = vec(Float64.(n1_pre_up_arr[relu_layer_idx]))
                n1_dn   = vec(Float64.(n1_pre_dn_arr[relu_layer_idx]))
                diff_up = vec(Float64.(diff_up_arr[relu_layer_idx]))
                diff_dn = vec(Float64.(diff_dn_arr[relu_layer_idx]))
                u_fromA = n1_up .+ diff_up
                l_fromA = n1_dn .+ diff_dn
                # Shape-tolerant intersection: only when lengths match.
                if length(u_fromA) == length(u_hull)
                    u_tight = min.(u_hull, u_fromA)
                    l_tight = max.(l_hull, l_fromA)
                else
                    u_tight = u_hull
                    l_tight = l_hull
                end
            else
                u_tight = u_hull
                l_tight = l_hull
            end

            # 3. Store per-ReLU-layer N2 absolute bounds (flat vectors)
            push!(out_up, copy(u_tight))
            push!(out_dn, copy(l_tight))

            # Push the zonotope through the ReLU, with the tightened [l, u] as each neuron's box for the ReLU transformer.
            if zono_active
                n = length(center)
                new_cols = Vector{Float64}[]
                for i in 1:n
                    u_i = u_tight[i]
                    l_i = l_tight[i]
                    if u_i <= 0.0
                        # Stable inactive: clip to zero
                        center[i] = 0.0
                        gens[i, :] .= 0.0
                    elseif l_i >= 0.0
                        # Stable active: pass through (no change)
                    else
                        # Split: DeepZ relaxation  relu(x) ≈ λx + μ ± μ·ε_new
                        λ = u_i / (u_i - l_i)
                        μ = -u_i * l_i / (2.0 * (u_i - l_i))
                        center[i] = λ * center[i] + μ
                        gens[i, :] .*= λ
                        col = zeros(n)
                        col[i] = μ
                        push!(new_cols, col)
                    end
                end
                if !isempty(new_cols)
                    gens = hcat(gens, hcat(new_cols...))
                end
                # Refresh interval state for the next layer
                abs_sum = vec(sum(abs.(gens), dims=2))
                abs_up   = center .+ abs_sum
                abs_down = center .- abs_sum
            else
                # Interval mode: clip to [0, max(0, u)]
                abs_up   = max.(0.0, abs_up)
                abs_down = .- max.(0.0, .- abs_down)
            end
        end
    end

    # Hand the result to the copy this pass was run for.
    if target == :clean
        n2_abs_up_bounds_clean   = out_up
        n2_abs_down_bounds_clean = out_dn
    else
        # A layer-count mismatch would shift every downstream relu_layer_idx lookup onto the
        # neighbouring layer, so refuse the result rather than store it.
        if length(out_up) != length(n2_abs_up_bounds_clean)
            error("compute_n2_bounds_zonotope_with_n1_tighten: perturbed pass produced $(length(out_up)) " *
                  "ReLU layers but the clean pass produced $(length(n2_abs_up_bounds_clean)); " *
                  "the two passes must agree layer for layer")
        end
        # The clean box contains the perturbed region, so the clean pass's bounds are valid for
        # the perturbed copy too. Intersecting makes the split monotone by construction: it can
        # never come out looser than the single pass it replaces, whatever the zonotope's own
        # approximations do at a given layer.
        for li in eachindex(out_up)
            cu = vec(Float64.(n2_abs_up_bounds_clean[li]))
            cd = vec(Float64.(n2_abs_down_bounds_clean[li]))
            if length(cu) == length(out_up[li])
                out_up[li] .= min.(out_up[li], cu)
                out_dn[li] .= max.(out_dn[li], cd)
            end
        end
        n2_abs_up_bounds_pert   = out_up
        n2_abs_down_bounds_pert = out_dn
    end

    println("compute_n2_bounds_zonotope_with_n1_tighten [$tag]: populated $(length(out_up)) ReLU layers")
end

# Conditional Triangle inputs: per-neuron perturbation-difference intervals + per-copy pre-activation bounds.
function compute_n2_pert_relaxation_bounds(nn2, I_pert_up_init, I_pert_down_init)
    global relu_n2pert_up_bounds, relu_n2pert_down_bounds
    global n2_preact_up_bounds, n2_preact_down_bounds

    relu_n2pert_up_bounds   = Array{Float64}[]
    relu_n2pert_down_bounds = Array{Float64}[]
    n2_preact_up_bounds     = Array{Float64}[]
    n2_preact_down_bounds   = Array{Float64}[]

    # Running perturbation interval: z_n2_pert - z_n2_org
    pert_up   = copy(Float64.(I_pert_up_init))
    pert_down = copy(Float64.(I_pert_down_init))

    # N2 post-activation bounds, initialised to the input domain
    n2_act_down, n2_act_up = input_domain_shaped(size(I_pert_up_init))

    n2_pre_up_cur   = Float64[]
    n2_pre_down_cur = Float64[]

    for (layer_idx, l) in enumerate(nn2.layers)
        if occursin("Flatten", string(typeof(l)))
            if ndims(pert_up) > 1
                pert_up     = vec(pert_up   |> l)
                pert_down   = vec(pert_down |> l)
                n2_act_up   = vec(n2_act_up   |> l)
                n2_act_down = vec(n2_act_down |> l)
            end

        elseif occursin("Linear", string(typeof(l)))
            W2 = Float64.(transpose(l.matrix))
            b2 = Float64.(l.bias)

            # pert: W2 * pert_prev  (bias cancels in the difference)
            rp_min, rp_max = interval_matrix_vector_multiplication(W2, W2, pert_down, pert_up)
            pert_down = rp_min
            pert_up   = rp_max

            # N2 pre-activation bounds: W2 * a_n2 + b2
            rn_min, rn_max = interval_matrix_vector_multiplication(W2, W2, n2_act_down, n2_act_up)
            n2_pre_up_cur   = rn_max .+ b2
            n2_pre_down_cur = rn_min .+ b2

        elseif occursin("Conv", string(typeof(l)))
            F2 = Float64.(l.filter)
            b2 = Float64.(l.bias)
            zero_bias = zeros(Float64, length(b2))

            pert_4d_down = ndims(pert_down) == 4 ? pert_down : reshape(pert_down, 1, :, 1, 1)
            pert_4d_up   = ndims(pert_up)   == 4 ? pert_up   : reshape(pert_up,   1, :, 1, 1)
            n2_4d_down   = ndims(n2_act_down) == 4 ? n2_act_down : reshape(n2_act_down, 1, :, 1, 1)
            n2_4d_up     = ndims(n2_act_up)   == 4 ? n2_act_up   : reshape(n2_act_up,   1, :, 1, 1)

            # pert = F2 * pert_prev
            rp_min, rp_max = interval_conv2d_bounds(F2, F2, pert_4d_down, pert_4d_up, zero_bias, l.stride, l.padding)
            pert_down = rp_min
            pert_up   = rp_max

            # N2 preact bounds
            rn_min, rn_max = interval_conv2d_bounds(F2, F2, n2_4d_down, n2_4d_up, Float64.(b2), l.stride, l.padding)
            n2_pre_up_cur   = rn_max
            n2_pre_down_cur = rn_min

        elseif occursin("ReLU", string(typeof(l)))
            # Save pre-ReLU bounds for relaxation decisions in core_ops.jl
            push!(relu_n2pert_up_bounds,   copy(pert_up))
            push!(relu_n2pert_down_bounds, copy(pert_down))
            push!(n2_preact_up_bounds,     copy(n2_pre_up_cur))
            push!(n2_preact_down_bounds,   copy(n2_pre_down_cur))

            # Clip perturbation intervals through ReLU.
            # Tighter per-neuron clipping: if both N2(x) and N2(x') neurons
            # are in the same activation state, we can preserve or zero the pert interval.
            for i in eachindex(pert_up)
                l_n2     = n2_pre_down_cur[i]             # N2(x) preact lower
                u_n2     = n2_pre_up_cur[i]               # N2(x) preact upper
                l_n2_p   = l_n2 + pert_down[i]            # N2(x') preact lower
                u_n2_p   = u_n2 + pert_up[i]              # N2(x') preact upper

                if l_n2 >= 0 && l_n2_p >= 0
                    # both active: post-ReLU pert = pre-ReLU pert, keep as-is
                elseif u_n2 <= 0 && u_n2_p <= 0
                    # both inactive: post-ReLU pert = 0
                    pert_up[i]   = 0.0
                    pert_down[i] = 0.0
                else
                    # mixed: conservative non-expansive clipping
                    pert_up[i]   = max(0.0, pert_up[i])
                    pert_down[i] = -max(0.0, -pert_down[i])
                end
            end

            # N2 post-activation bounds
            n2_act_up   = max.(0.0, n2_pre_up_cur)
            n2_act_down = max.(0.0, n2_pre_down_cur)
        end
    end

    println("compute_n2_pert_relaxation_bounds: populated $(length(relu_n2pert_up_bounds)) ReLU layers")
end

