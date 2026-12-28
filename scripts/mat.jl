using Plots
using Revise
using IPoS
using Random
using LinearAlgebra

function add_noise!(
    A::AbstractMatrix{<:AbstractFloat};
    δ::Real=0.01,
    rng::AbstractRNG=Random.default_rng()
)
    N = size(A)[2]

    for i in 1:size(A)[1]
        σ = δ * norm(A[i, :]) / sqrt(N)

        for j in 1:size(A)[2]
            A[i, j] += σ * randn(rng)
        end
    end

    return nothing
end

L = 10000.0
T = 200.0

nd = 150
nt = 1000


domain_points = range(0, L, nd)

h_gorge(x, y) = (110 + 80.0 * exp(-((x / 10000 - 0.5) * 10)^2 - y / 10000)) + 40y / 10000
c_gorge(x, y) = sqrt(10 * h_gorge(x, y))

q_gauss_centered_oblate(x, y) = 15.0 * exp(-((x / 10000 - 0.5)^2 * 2 + (y / 10000 - 0.5) ^ 2) * 50) * x / 10000 * y / 10000 * (1 - x / 10000) * (1 - y / 10000)
q_gauss_multiple(x, y) = 15.0 * (exp(-((x / 10000 - 0.3)^2 + (y / 10000 - 0.5) ^ 2 * 0.5) * 100) - exp(-((x / 10000 - 0.6)^2 + (y / 10000 - 0.6) ^ 2) * 500)) * x / 10000 * y / 10000 * (1 - x / 10000) * (1 - y / 10000)
q_zero(x, y) = 0
qs = [q_gauss_centered_oblate, q_gauss_multiple]

recs1 = [5000 1500; 5000 8500; 1500 5000; 8500 5000; 7000 8500; 3000 7000; 7000 3000; 2500 1500]
recs2 = [5000 1500; 5000 8500; 1500 5000; 8500 5000; 8500 7000; 7000 8500; 3000 7000; 7000 3000; 1500 2500; 2500 1500]
recs3 = [5000 1500; 5000 8500; 1500 5000; 8500 5000; 8500 7000; 7000 8500; 3000 7000; 7000 3000; 1500 2500; 2500 1500; 6100 2000; 4000 7900]

recs4 = [1000 1000; 1000 2333; 1000 3666; 1000 4999; 1000 6333; 1000 7666; 1000 9000; 2000 9000; 2000 1000]
recs5 = [1000 1000; 1000 2000; 1000 3000; 1000 4000; 1000 5000; 1000 6000; 1000 7000; 1000 8000; 1000 9000; 2000 9000; 2000 1000]
recs6 = [1000 1000; 1000 1800; 1000 2600; 1000 3400; 1000 4200; 1000 5000; 1000 5800; 1000 6600; 1000 7400; 1000 8200; 1000 9000; 2000 9000; 2000 1000]

recs_configs = [recs1, recs2, recs3, recs4, recs5, recs6]

noise_n_trunc = [(0, nothing) (0.05, 1e-3) (0.1, 1e-2)]

svd_values = []

for (i, q) in enumerate(qs)
    q_fig = heatmap(
        domain_points,
        domain_points,
        q.(domain_points', domain_points),
        xlabel="x, m",
        ylabel="y, m",
        colorbar_title="q, m",
        size=(700, 550)
    )

    savefig(q_fig, "imgs/q $i.png")
end

for (rec_index, recs_cfg) in enumerate(recs_configs)
    recs_fig = scatter(recs_cfg[:, 1], recs_cfg[:, 2], xlims=(0, L), ylims=(0, L))
    savefig(recs_fig, "imgs/recs $rec_index.png")

    rec_coords = [
        CartesianIndex(
            Int(round(row[1] / 10000 * nd)),
            Int(round(row[2] / 10000 * nd))
        )
        for row in eachrow(recs_cfg)
    ]

    rec_data = zeros(Float64, length(rec_coords), nt)
    dip = DiscreteInverseProblem(
        L=L, T=T,
        nd=nd, nt=nt,
        c=c_gorge,
        receivers_coords=rec_coords,
        receivers_data_ref=rec_data
    )

    d = svd(compute_sysmat(dip))
    push!(svd_values, d.S)
    println(rec_index)
    for (noise_level, rtol) in noise_n_trunc
        if isnothing(rtol)
            d_inv = pinv(d)
        else
            d_inv = pinv(d, rtol=rtol)
        end

        for (q_index, q) in enumerate(qs)
            params_str = "m rec$rec_index noise $noise_level q$q_index"
            println(params_str)

            dp = DirectProblem(L, T, c_gorge, q)
            ddp = DiscreteDirectProblem(problem=dp, nd=nd, nt=nt)

            rec_data .= 0
            generate_receivers_data!(ddp, rec_coords, rec_data)
            add_noise!(rec_data, δ=noise_level)

            dip = DiscreteInverseProblem(
                L=L, T=T,
                nd=nd, nt=nt,
                c=c_gorge,
                receivers_coords=rec_coords,
                receivers_data_ref=rec_data
            )

            q_ref = q.(domain_points', domain_points)'
            f_vec = @view rec_data[:]
            temp = d_inv * f_vec
            q_sol = reshape(temp, (nd - 2, nd - 2))
            q_sol_full = zeros(Float64, (nd, nd))
            q_sol_full[2 : end - 1, 2 : end - 1] .= q_sol

            diff_fig = heatmap(
                domain_points,
                domain_points,
                abs.(q.(domain_points', domain_points) - q_sol_full'),
                xlabel="x, m",
                ylabel="y, m",
                colorbar_title="|q_ref - q_rec|, m",
                size=(700, 550)
            )
            q_fig = heatmap(
                domain_points,
                domain_points,
                q_sol_full',
                xlabel="x, m",
                ylabel="y, m",
                colorbar_title="q_rec, m",
                size=(700, 550)
            )
            
            
            savefig(diff_fig, "imgs/diff $params_str.png")
            savefig(q_fig, "imgs/q $params_str.png")
            
            ddp.q = q_sol_full
            generate_receivers_data!(ddp, dip.receivers_coords, dip.receivers_data_curr)

            temp = zeros(size(dip.receivers_data_curr))
            println("J = ", J(dip.receivers_data_curr, dip.receivers_data_ref, temp))
            println("Error = ", norm(q_sol_full - q_ref) / sqrt(length(q_ref)))
        end
    end
end
