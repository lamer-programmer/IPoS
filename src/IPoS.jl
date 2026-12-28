module IPoS

using Revise
using Base.Threads
using LoopVectorization
using Plots
using LinearAlgebra

mutable struct DiscreteInverseProblem
    L::Float64
    T::Float64

    nd::Int64
    nt::Int64

    # (количество приёмников)
    receivers_coords::Vector{CartesianIndex{2}}
    # (количество приёмников, nt)
    receivers_data_ref::Matrix{Float64}
    receivers_data_curr::Matrix{Float64}

    # средние значения скорости, умноженные на (tau/h)^2
    # (nd - 2, nd - 1)
    c2_h::Matrix{Float64}
    # (nd - 1, nd - 2)
    c2_v::Matrix{Float64}

    # (nd, nd) -- предаллоцированный массив для решения обратной задачи
    q::Matrix{Float64}

    # предаллоцированные массивы для хранения решений прямой и сопряжённой задач
    # (nd, nd) -- должны быть нулевыми или использованными.
    a_next::Matrix{Float64}
    a_curr::Matrix{Float64}
    a_prev::Matrix{Float64}

    s_mat::Matrix{Float64}
end

function DiscreteInverseProblem(;
    L::Float64, T::Float64,
    nd::Int64, nt::Int64,
    c::Function,
    receivers_coords::Vector{CartesianIndex{2}},
    receivers_data_ref::Matrix{Float64},
)
    τ::Float64 = T / (nt - 1)
    h::Float64 = L / (nd - 1)
    τdh2::Float64 = (τ / h)^2

    domain_points = range(0, L, nd)

    # (nd, nd)
    q_arr = zeros(Float64, (nd, nd))
    c2 = c.(domain_points, domain_points') .^ 2

    # (nd - 2, nd - 1)
    c2_h = τdh2 * (c2[2:end-1, 1:end-1] + c2[2:end-1, 2:end]) * 0.5
    # (nd - 1, nd - 2)
    c2_v = τdh2 * (c2[1:(end-1), 2:(end-1)] + c2[2:end, 2:(end-1)]) * 0.5

    a_next = zeros(Float64, (nd, nd))
    a_curr = zeros(Float64, (nd, nd))
    a_prev = zeros(Float64, (nd, nd))

    receivers_data_curr = zeros(Float64, size(receivers_data_ref))

    s_mat = zeros(Float64, (nd, nd))

    return DiscreteInverseProblem(
        L, T,
        nd, nt,
        receivers_coords, receivers_data_ref, receivers_data_curr,
        c2_h, c2_v,
        q_arr,
        a_next, a_curr, a_prev,
        s_mat
    )
end


struct DirectProblem
    L::Float64
    T::Float64

    c::Function
    q::Function
end

mutable struct DiscreteDirectProblem
    L::Float64
    T::Float64

    nd::Int64
    nt::Int64

    # средние значения скорости, умноженные на (tau/h)^2
    # (nd - 2, nd - 1)
    c2_h::Matrix{Float64}
    # (nd - 1, nd - 2)
    c2_v::Matrix{Float64}

    # (nd, nd) -- на границе дожно быть равно нулю!!!
    q::Matrix{Float64}

    # (nd, nd) -- должны быть нулевыми или использованными.
    p_next::Matrix{Float64}
    p_curr::Matrix{Float64}
    p_prev::Matrix{Float64}
end

function DiscreteDirectProblem(
    inv_problem::DiscreteInverseProblem,
)
    DiscreteDirectProblem(
        inv_problem.L, inv_problem.T,
        inv_problem.nd, inv_problem.nt,
        inv_problem.c2_h, inv_problem.c2_v, inv_problem.q,
        inv_problem.a_next, inv_problem.a_curr, inv_problem.a_prev,
    )
end

function DiscreteDirectProblem(; 
    problem::DirectProblem,
    nd::Int64, nt::Int64,
)
    τ::Float64 = problem.T / (nt - 1)
    h::Float64 = problem.L / (nd - 1)
    τdh2::Float64 = (τ / h)^2

    domain_points = range(0, problem.L, nd)

    # (nd, nd)
    q = problem.q.(domain_points, domain_points')
    # q[1, :] .= 0
    # q[2, :] .= 0
    # q[end, :] .= 0
    # q[end - 1, :] .= 0
    # q[:, 2] .= 0

    # q[:, 1] .= 0
    # q[:, end] .= 0
    # q[:, end - 1] .= 0

    c2 = problem.c.(domain_points, domain_points') .^ 2

    # (nd - 2, nd - 1)
    c2_h = τdh2 * (c2[2 : end - 1, 1 : end - 1] + c2[2 : end - 1, 2 : end]) * 0.5
    # (nd - 1, nd - 2)
    c2_v = τdh2 * (c2[1:(end-1), 2:(end-1)] + c2[2:end, 2:(end-1)]) * 0.5

    p_next = zeros(Float64, (nd, nd))
    p_curr = zeros(Float64, (nd, nd))
    p_prev = zeros(Float64, (nd, nd))

    DiscreteDirectProblem(
        problem.L, problem.T, 
        nd, nt,
        c2_h, c2_v, q, 
        p_next, p_curr, p_prev
    )
end


mutable struct DiscreteAdjointProblem
    # (количество приёмников)
    receivers_coords::Vector{CartesianIndex{2}}
    # (количество приёмников, nt) -- текущие показания приёмников
    receivers_data_curr::Matrix{Float64}
    # (количество приёмников, nt) -- референсные показания приёмников
    receivers_data_ref::Matrix{Float64}
    
    nd::Int64
    nt::Int64

    τ::Float64
    h::Float64

    # средние значения скорости, умноженные на (tau/h)^2
    c2_h::Matrix{Float64}
    c2_v::Matrix{Float64}

    # (nd, nd) -- должны быть нулевыми или использованными.
    λ_prev::Matrix{Float64}
    λ_curr::Matrix{Float64}
    λ_next::Matrix{Float64}

    s_mat::Matrix{Float64}
end

function DiscreteAdjointProblem(
    inv_problem::DiscreteInverseProblem,
)
    return DiscreteAdjointProblem(
        inv_problem.receivers_coords,
        inv_problem.receivers_data_curr, inv_problem.receivers_data_ref,
        inv_problem.nd, inv_problem.nt,
        inv_problem.T / (inv_problem.nt - 1), inv_problem.L / (inv_problem.nd - 1),
        inv_problem.c2_h, inv_problem.c2_v,
        inv_problem.a_prev, inv_problem.a_curr, inv_problem.a_next,
        inv_problem.s_mat

    )
end

function DiscreteAdjointProblem(;
    # (количество приёмников)
    receivers_coords::Vector{CartesianIndex{2}},
    # (количество приёмников, nt) -- текущие показания приёмников
    receivers_data_curr::Matrix{Float64},
    # (количество приёмников, nt) -- референсные показания
    receivers_data_ref::Matrix{Float64},
    c2_h::Matrix{Float64}, c2_v::Matrix{Float64},
    nd::Int64, nt::Int64,
    h::Float64, τ::Float64,
    s_mat::Matrix{Float64}
)
    λ_prev = zeros(Float64, (nd, nd))
    λ_curr = zeros(Float64, (nd, nd))
    λ_next = zeros(Float64, (nd, nd))

    return DiscreteAdjointProblem(
        receivers_coords,
        receivers_data_curr,
        receivers_data_ref,
        nd, nt, τ, h,
        c2_h, c2_v,
        λ_prev, λ_curr, λ_next,
        s_mat,
    )
end


# TODO: переделать на более оптимальный вариант
function S(
    i::Int64, j::Int64, n::Int64,
    rec_coords::Vector{CartesianIndex{2}},
    rec_curr::Matrix{Float64}, rec_ref::Matrix{Float64}
)
    idx = CartesianIndex(i, j)
    nn = size(rec_coords)[1]

    counter::Float64 = 0.0

    for i in 1 : nn
        counter += (idx == rec_coords[i]) * (rec_curr[i, n] - rec_ref[i, n])
    end

    return counter

    # for (i, rec) in enumerate(rec_coords)
    #     if idx == rec
    #         return rec_curr[i, n] - rec_ref[i, n]
    #     end
    # end

    return 0.0
end

# решает сопряжённую задачу и сохраняет в структуре задачи последние три временных слоя
function calc_adjoint_values!(problem::DiscreteAdjointProblem)
    rec_coords = problem.receivers_coords
    rec_curr = problem.receivers_data_curr
    rec_ref = problem.receivers_data_ref

    s_mat = problem.s_mat

    nd = problem.nd
    nt = problem.nt

    c2_h = problem.c2_h
    c2_v = problem.c2_v

    λ_prev = problem.λ_prev
    λ_curr = problem.λ_curr
    λ_next = problem.λ_next

    λ_next .= 0
    
    #######
    for rec_idx in 1:length(rec_coords)
        rec = rec_coords[rec_idx]
        s_mat[rec[1], rec[2]] = rec_curr[rec_idx, nt] - rec_ref[rec_idx, nt]
    end
    #######

    for j in 2 : nd - 1
        for i in 2 : nd - 1
            # λ_curr[i, j] = -S(i, j, nt, rec_coords, rec_curr, rec_ref)
            λ_curr[i, j] = -s_mat[i, j]
        end
    end

    for n in range(nt - 1, 2, step=-1)
        #######
        for rec_idx in 1:length(rec_coords)
            rec = rec_coords[rec_idx]
            s_mat[rec[1], rec[2]] = rec_curr[rec_idx, n] - rec_ref[rec_idx, n]
        end
        #######

        for j in 2:(nd-1)
            for i in 2:nd-1
                @inbounds λ_prev[i, j] = 2 * λ_curr[i, j] - λ_next[i, j] + (
                    c2_v[i, j-1] * (λ_curr[i+1, j] - λ_curr[i, j]) -
                    c2_v[i-1, j-1] * (λ_curr[i, j] - λ_curr[i-1, j]) +
                    c2_h[i-1, j] * (λ_curr[i, j+1] - λ_curr[i, j]) -
                    c2_h[i-1, j-1] * (λ_curr[i, j] - λ_curr[i, j-1])
                # ) - S(i, j, n, rec_coords, rec_curr, rec_ref)
                ) - s_mat[i, j]
            end
        end

        λ_curr, λ_prev = λ_prev, λ_curr
        λ_prev, λ_next = λ_next, λ_prev
    end

    problem.λ_prev = λ_prev
    problem.λ_curr = λ_curr
    problem.λ_next = λ_next
end

function calc_grads!(ap::DiscreteAdjointProblem, grads::Matrix{Float64})
    nd = ap.nd
    λ1 = ap.λ_curr
    λ2 = ap.λ_next

    c2_h = ap.c2_h
    c2_v = ap.c2_v

    #######
    for rec_idx in 1:length(ap.receivers_coords)
        rec = ap.receivers_coords[rec_idx]
        ap.s_mat[rec[1], rec[2]] = ap.receivers_data_curr[rec_idx, 1] - ap.receivers_data_ref[rec_idx, 1]
    end
    #######

    for j in 2:nd-1
        for i in 2:nd-1
            @inbounds grads[i, j] = λ2[i, j] - λ1[i, j] - 0.5 * (
                c2_v[i, j-1] * (λ1[i+1, j] - λ1[i, j]) -
                c2_v[i-1, j-1] * (λ1[i, j] - λ1[i-1, j]) +
                c2_h[i-1, j] * (λ1[i, j+1] - λ1[i, j]) -
                c2_h[i-1, j-1] * (λ1[i, j] - λ1[i, j-1])
            # ) + S(i, j, 1, ap.receivers_coords, ap.receivers_data_curr, ap.receivers_data_ref)
            ) + ap.s_mat[i, j]
        end
    end
end

function J(curr::Matrix{Float64}, ref::Matrix{Float64}, temp::AbstractMatrix)
    @. temp = curr - ref
    return 0.5 * norm(temp)^2
end

# receivers - (количество приёмников)
# receivers_data - (количество приёмников, nt)
function generate_receivers_data!(
    problem::DiscreteDirectProblem,
    receivers::Vector{CartesianIndex{2}},
    receivers_data::Matrix{Float64}
)
    p_next = problem.p_next
    p_curr = problem.p_curr
    p_prev = problem.p_prev

    q = problem.q
    
    nd = problem.nd
    nt = problem.nt
    
    # (nd - 2, nd - 1)
    c2_h = problem.c2_h
    # (nd - 1, nd - 2)
    c2_v = problem.c2_v

    @inbounds for j in 2 : nd - 1
        for i in 2 : nd - 1
            p_prev[i, j] = q[i, j]
        end
    end

    @inbounds for j in 2:(nd-1)
        for i in 2 : nd - 1
            p_curr[i, j] = p_prev[i, j] + 0.5 * (
                c2_v[i, j - 1] * (p_prev[i + 1, j] - p_prev[i, j]) -
                c2_v[i - 1, j - 1] * (p_prev[i, j] - p_prev[i - 1, j]) + 
                c2_h[i - 1, j] * (p_prev[i, j + 1] - p_prev[i, j]) - 
                c2_h[i - 1, j - 1] * (p_prev[i, j] - p_prev[i, j - 1])
            )
        end
    end

    @views receivers_data[:, 1] .= p_prev[receivers]
    @views receivers_data[:, 2] .= p_curr[receivers]

    for n in 3:nt
        for j in 2:nd-1
            for i in 2 : nd - 1
                @inbounds p_next[i, j] = 2 * p_curr[i, j] - p_prev[i, j] + (
                    c2_v[i, j - 1] * (p_curr[i + 1, j] - p_curr[i, j]) -
                    c2_v[i - 1, j - 1] * (p_curr[i, j] - p_curr[i - 1, j]) + 
                    c2_h[i - 1, j] * (p_curr[i, j + 1] - p_curr[i, j]) - 
                    c2_h[i - 1, j - 1] * (p_curr[i, j] - p_curr[i, j - 1])
                )
            end
        end

        p_curr, p_next = p_next, p_curr
        p_prev, p_next = p_next, p_prev

        @views receivers_data[:, n] .= p_curr[receivers]
    end
end


function L(q::Matrix{Float64}, lq::Matrix{Float64}, h::Float64)
    nd = size(q)[1]

    h2inv = (1 / h)^2

    for i in 2 : nd - 1
        for j in 2 : nd - 1
            lq[i, j] = h2inv * (q[i + 1, j] + q[i - 1, j] + q[i, j + 1] + q[i, j - 1] - 4 * q[i, j])
        end
    end
end


function grad_solve1!(ip::DiscreteInverseProblem, max_it::Int64, γ::Float64, q_ref::AbstractMatrix)
    dp = DiscreteDirectProblem(ip)
    ap = DiscreteAdjointProblem(ip)

    grads = zeros(Float64, ip.nd, ip.nd)
    history = zeros(Float64, max_it + 1)
    history_q = zeros(Float64, max_it + 1)

    q = ip.q
    q_m = ones(Float64, ip.nd, ip.nd)
    q_old = zeros(Float64, ip.nd, ip.nd)

    g_m = zeros(Float64, ip.nd, ip.nd)
    g = zeros(Float64, ip.nd, ip.nd)
    dg = zeros(Float64, ip.nd, ip.nd)
    dq = zeros(Float64, ip.nd, ip.nd)
    temp = zeros(Float64, ip.nd, ip.nd)
    temp1 = zeros(Float64, size(ip.receivers_data_ref))

    ip.q = q_m
    dp.q = q_m

    generate_receivers_data!(dp, ip.receivers_coords, ip.receivers_data_curr)
    calc_adjoint_values!(ap)
    calc_grads!(ap, g_m)

    ip.q = q
    dp.q = ip.q
    q_old .= q

    @time for i in 1:max_it
        generate_receivers_data!(dp, ip.receivers_coords, ip.receivers_data_curr)

        history[i] = J(ip.receivers_data_curr, ip.receivers_data_ref, temp1)
        # if i % 100 == 0
        #     println("Iteration = ", i)
        #     # display(plot(history[1:i], yaxis=:log, xlabel="Iterations", ylabel="J", legend=false,))
        # end

        calc_adjoint_values!(ap)
        calc_grads!(ap, grads)

        g .= grads

        @. dg = g - g_m
        @. dq = q - q_m
        @. g_m = g
        @. q_m = q

        l = sqrt(γ * norm(dg) / norm(dq))

        @. temp = dg - l^2 * dq
        μ = sqrt(norm(temp) / norm(dq))
        # μ = sqrt(norm(dg .- l^2 .* dq) / norm(dq))

        α = 4 / (l + μ)^2
        β = ((l - μ) / (l + μ))^2

        @. q = q - α * g + β * dq

        @. temp = q - q_ref
        history_q[i] = norm(temp) / sqrt(length(q))
        # q_old .= q
    end

    # println(history[length(history) - 1])
    return (history, history_q)
end

export grad_solve1!

function grad_solve!(ip::DiscreteInverseProblem, max_it::UInt64, α::Float64, γ::Float64, β::Float64)
    dp = DiscreteDirectProblem(ip)
    ap = DiscreteAdjointProblem(ip)

    q = ip.q
    q_prev = q[:, :]
    q_temp = q[:, :]

    lq = zeros(Float64, (ip.nd, ip.nd))
    grads = zeros(Float64, ip.nd, ip.nd)
    history = zeros(Float64, (max_it + 1,))

    # gr()

    @time for i in 1:max_it
        q .= q_temp .+ β * (q_temp .- q_prev)
        q_prev .= q_temp

        @time generate_receivers_data!(dp, ip.receivers_coords, ip.receivers_data_curr)
        
        history[i] = J(ip.receivers_data_curr, ip.receivers_data_ref)
        display(plot(history[1 : i]))
        
        @time calc_adjoint_values!(ap)

        calc_grads!(ap, grads)
        L(q, lq, ap.h)
        @. q_temp = q - α * (grads - γ * lq)
        # q_prev, q .= q, q_prev
    end

    generate_receivers_data!(dp, ip.receivers_coords, ip.receivers_data_curr)
    history[max_it + 1] = J(ip.receivers_data_curr, ip.receivers_data_ref)
    # display(plot(history[1:max_it+1]))

    return history
end


function grad_solve2!(ip::DiscreteInverseProblem, max_it::Int64, α::Float64)
    dp = DiscreteDirectProblem(ip)
    ap = DiscreteAdjointProblem(ip)

    q = ip.q
    q_prev = q[:, :]
    q_temp = q[:, :]

    lq = zeros(Float64, (ip.nd, ip.nd))
    grads = zeros(Float64, ip.nd, ip.nd)
    history = zeros(Float64, (max_it + 1,))

    # gr()

    @time for i in 1:max_it
        # q .= q_temp .+ β * (q_temp .- q_prev)
        # q_prev .= q_temp

        @time generate_receivers_data!(dp, ip.receivers_coords, ip.receivers_data_curr)

        history[i] = J(ip.receivers_data_curr, ip.receivers_data_ref)
        display(plot(history[1:i]))

        @time calc_adjoint_values!(ap)

        calc_grads!(ap, grads)
        L(q, lq, ap.h)
        @. q = q - α * grads
        # q_prev, q .= q, q_prev
    end

    generate_receivers_data!(dp, ip.receivers_coords, ip.receivers_data_curr)
    history[max_it+1] = J(ip.receivers_data_curr, ip.receivers_data_ref)
    # display(plot(history[1:max_it+1]))

    return history
end

export grad_solve2!

# МАТРИЧНЫЙ МЕТОД

function coords2idxs(coords::Vector{CartesianIndex{2}}, rows::Int64)::Vector{Int64}
    n = length(coords)
    idxs::Vector{Int64} = zeros(Int64, n)

    for i in 1 : n
        idxs[i] = (coords[i][2] - 1) * rows + coords[i][1]
    end

    return idxs
end

function coords2idxsm1(coords::Vector{CartesianIndex{2}}, rows::Int64)::Vector{Int64}
    n = length(coords)
    idxs::Vector{Int64} = zeros(Int64, n)

    for i in 1:n
        idxs[i] = (coords[i][2] - 2) * (rows - 2) + coords[i][1] - 1
    end

    return idxs
end


# вычисляет матрицу системы уравнений для матричного метода
function compute_sysmat(ip::DiscreteInverseProblem)::Matrix{Float64}
    nt = ip.nt
    nd = ip.nd
    nk = length(ip.receivers_coords)

    idx_center::Int64 = 0
    idx_up::Int64 = 0
    idx_down::Int64 = 0
    idx_left::Int64 = 0
    idx_right::Int64 = 0
    idx_current::Int64 = 0

    c2_v = ip.c2_v
    c2_h = ip.c2_h

    c_prev::Matrix{Float64} = Matrix{Float64}(I, nd * nd, nd * nd)
    c_curr::Matrix{Float64} = zeros(Float64, nd * nd, nd * nd)
    d::Matrix{Float64} = zeros(nt * nk, (nd - 2) * (nd - 2))

    rec_idxsm1::Vector{Int64} = coords2idxsm1(ip.receivers_coords, nd)
    rec_idxs::Vector{Int64} = coords2idxs(ip.receivers_coords, nd)

    # заполняем первый временной блок. Матрица C1 -- единичная
    for k in 1:nk
        d[k, rec_idxsm1[k]] = 1.0
    end

    # заполняем второй временной блок. Матрица C2 = 1/2 B
    for j in 2:(nd-1)
        for i in 2:(nd-1)
            idx_center = (j - 1) * nd + i
            idx_up = (j - 1) * nd + i + 1
            idx_down = (j - 1) * nd + i - 1
            idx_left = (j - 2) * nd + i
            idx_right = j * nd + i

            c_curr[idx_center, idx_center] = 1 - 0.5 * (
                c2_v[i, j-1] + c2_v[i-1, j-1] + c2_h[i-1, j] + c2_h[i-1, j-1]
            )

            c_curr[idx_center, idx_up] = 0.5 * c2_v[i, j-1]
            c_curr[idx_center, idx_down] = 0.5 * c2_v[i-1, j-1]
            c_curr[idx_center, idx_left] = 0.5 * c2_h[i-1, j-1]
            c_curr[idx_center, idx_right] = 0.5 * c2_h[i-1, j]
        end
    end

    for k in 1:nk
        for j in 2:(nd-1)
            for i in 2:(nd-1)
                d[nk+k, (j-2)*(nd-2)+i-1] = c_curr[rec_idxs[k], (j-1)*nd+i]
            end
        end
    end

    # заполняем остальные временные блоки. Матрица Cn = BC(n-1) - C(n-2)
    for n in 3:nt
        @tturbo for j1 in 2:(nd-1)
            for i1 in 2:(nd-1)
                idx_current = (j1 - 1) * nd + i1

                for j2 in 2:(nd-1)
                    for i2 in 2:(nd-1)
                        idx_center = (j2 - 1) * nd + i2
                        idx_up = (j2 - 1) * nd + i2 + 1
                        idx_down = (j2 - 1) * nd + i2 - 1
                        idx_left = (j2 - 2) * nd + i2
                        idx_right = j2 * nd + i2

                        c_prev[idx_current, idx_center] = -c_prev[idx_current, idx_center] +
                            2 * c_curr[idx_current, idx_center] + (
                                c2_v[i2, j2-1] * (c_curr[idx_current, idx_up] - c_curr[idx_current, idx_center]) -
                                    c2_v[i2-1, j2-1] * (c_curr[idx_current, idx_center] - c_curr[idx_current, idx_down]) +
                                    c2_h[i2-1, j2] * (c_curr[idx_current, idx_right] - c_curr[idx_current, idx_center]) -
                                    c2_h[i2-1, j2-1] * (c_curr[idx_current, idx_center] - c_curr[idx_current, idx_left])
                            )
                    end
                end
            end
        end

        c_prev, c_curr = c_curr, c_prev

        for k in 1:nk
            for j in 2:(nd-1)
                for i in 2:(nd-1)
                    d[nk*(n-1)+k, (j-2)*(nd-2)+i-1] = c_curr[rec_idxs[k], (j-1)*nd+i]
                end
            end
        end
    end

    return d
end

function compute_sysmat1(ip::DiscreteInverseProblem; rtol=nothing)::Matrix{Float64}
    nt = ip.nt
    nd = ip.nd
    nk = length(ip.receivers_coords)

    idx_center::Int64 = 0
    idx_up::Int64 = 0
    idx_down::Int64 = 0
    idx_left::Int64 = 0
    idx_right::Int64 = 0
    idx_current::Int64 = 0

    c2_v = ip.c2_v
    c2_h = ip.c2_h

    c_prev::Matrix{Float64} = Matrix{Float64}(I, nd * nd, nd * nd)
    c_curr::Matrix{Float64} = zeros(Float64, nd * nd, nd * nd)
    d::Matrix{Float64} = zeros(nt * nk, (nd - 2) * (nd - 2))

    rec_idxs::Vector{Int64} = coords2idxs(ip.receivers_coords, nd)

    # заполняем первый временной блок. Матрица C1 -- единичная
    for k in 1 : nk
        d[k, rec_idxs[k]] = 1.0
    end

    # заполняем второй временной блок. Матрица C2 = 1/2 B
    for j in 2 : nd - 1
        for i in 2 : nd - 1
            idx_center = (j - 1) * nd + i
            idx_up = (j - 1) * nd + i + 1
            idx_down = (j - 1) * nd + i - 1
            idx_left = (j - 2) * nd + i
            idx_right = j * nd + i

            c_curr[idx_center, idx_center] = 1 - 0.5 * (
                c2_v[i, j - 1] + c2_v[i - 1, j - 1] + c2_h[i - 1, j] + c2_h[i - 1, j - 1]
            )

            c_curr[idx_center, idx_up] = 0.5 * c2_v[i, j - 1]
            c_curr[idx_center, idx_down] = 0.5 * c2_v[i-1, j-1]
            c_curr[idx_center, idx_left] = 0.5 * c2_h[i-1, j-1]
            c_curr[idx_center, idx_right] = 0.5 * c2_h[i-1, j]
        end
    end

    for k in 1 : nk
        for j in 2:(nd-1)
            for i in 2:(nd-1)
                d[nk + k, (j - 2) * (nd - 2) + i - 1] = c_curr[rec_idxs[k], (j - 1) * nd + i]
            end
        end
    end

    # заполняем остальные временные блоки. Матрица Cn = BC(n-1) - C(n-2)
    for n in 3 : nt
        @tturbo for j1 in 2 : nd - 1
            for i1 in 2 : nd - 1
                idx_current = (j1 - 1) * nd + i1

                for j2 in 2 : nd - 1
                    for i2 in 2 : nd - 1
                        idx_center = (j2 - 1) * nd + i2
                        idx_up = (j2 - 1) * nd + i2 + 1
                        idx_down = (j2 - 1) * nd + i2 - 1
                        idx_left = (j2 - 2) * nd + i2
                        idx_right = j2 * nd + i2

                        c_prev[idx_current, idx_center] = -c_prev[idx_current, idx_center] +
                            2 * c_curr[idx_current, idx_center] + (
                                c2_v[i2, j2 - 1] * (c_curr[idx_current, idx_up] - c_curr[idx_current, idx_center]) -
                                c2_v[i2 - 1, j2 - 1] * (c_curr[idx_current, idx_center] - c_curr[idx_current, idx_down]) + 
                                c2_h[i2 - 1, j2] * (c_curr[idx_current, idx_right] - c_curr[idx_current, idx_center]) - 
                                c2_h[i2 - 1, j2 - 1] * (c_curr[idx_current, idx_center] - c_curr[idx_current, idx_left])
                            )
                    end
                end
            end
        end

        c_prev, c_curr = c_curr, c_prev

        for k in 1:nk
            for j in 2 : nd - 1
                for i in 2 : nd - 1
                    d[nk * (n - 1) + k, (j - 2) * (nd - 2) + i - 1] = c_curr[rec_idxs[k], (j - 1) * nd + i]
                end
            end
        end
    end
    
    if isnothing(rtol)
        return pinv(d)
    else
        return pinv(d, rtol=rtol) # автоматическое урезание до приличного числа обусловленности
    end
    # return d_inv
end

function mat_solve(d::Matrix{Float64}, f::Matrix{Float64})::Matrix{Float64}
    nd::Int64 = sqrt(size(d)[2])

    q::Matrix{Float64} = zeros(Float64, nd, nd)
    q_vec = @view q[:]
    f_vec = @view f[:]

    r::Vector{Float64} = zeros(Float64, nd * nd)
    p::Vector{Float64} = zeros(Float64, nd * nd)
    x::Vector{Float64} = zeros(Float64, nd * nd)
    temp::Vector{Float64} = zeros(Float64, length(f))

    for s in 1 : nd * nd
        println(s)
        if s == 1
            # память выделять не хочется, поэтому сохраним результат в 
            # x, который потом всё равно перезапишется
            mul!(temp, d, q_vec)
            temp .-= f_vec
            mul!(r, d', temp)
        else
            coeff = 1 / dot(p, x)
            @. r -= x * coeff
        end

        coeff = 1 / dot(r, r)
        @. p += r * coeff

        mul!(temp, d, p)
        mul!(x, d', temp)

        coeff = 1 / dot(p, x)
        @. q_vec -= p * coeff
    end

    return q
end

function mat_solve1(d::Matrix{Float64}, f::Matrix{Float64})::Matrix{Float64}
    nd::Int64 = sqrt(size(d)[2])

    q::Matrix{Float64} = zeros(Float64, nd, nd)
    q_vec = @view q[:]
    f_vec = @view f[:]

    f1 = d' * f_vec
    a = d' * d

    r::Vector{Float64} = zeros(Float64, nd * nd)
    p::Vector{Float64} = zeros(Float64, nd * nd)
    x::Vector{Float64} = zeros(Float64, nd * nd)
    temp::Vector{Float64} = zeros(Float64, length(f1))

    for s in 1:(nd*nd)
        println(s)
        if s == 1
            # mul!(temp, a, q_vec)
            # temp .-= f1
            # mul!(r, d', temp)

            mul!(r, a, q_vec)
            r .-= f1

        else
            coeff = 1 / dot(p, x)
            @. r -= x * coeff
        end

        coeff = 1 / norm(r)^2
        @. p += r * coeff

        mul!(x, a, p)

        coeff = 1 / dot(p, x)
        @. q_vec -= p * coeff
    end

    return q
end


export DirectProblem
export DiscreteDirectProblem
export DiscreteAdjointProblem
export DiscreteInverseProblem

export generate_receivers_data!
export calc_adjoint_values!

export grad_solve!

export compute_sysmat
export compute_sysmat1
export mat_solve
export mat_solve1
export J

end
