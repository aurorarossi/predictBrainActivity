function Z_score_normalization(x; dims=2)
    μ = mean(x, dims=dims)
    σ = std(x, dims=dims)
    σ = ifelse.(σ .== 0, one(eltype(σ)), σ)
    return (x .- μ) ./ σ
end

function create_features_targets(x; num_timesteps=3)
    num_nodes = size(x, 1)
    num_windows = size(x, 2) - num_timesteps
    features = [
        reshape(x[:, i:i+num_timesteps-1], (1, num_nodes, num_timesteps))
        for i in 1:num_windows
    ]
    targets = [
        reshape(x[:, i+1:i+num_timesteps], (1, num_nodes, num_timesteps))
        for i in 1:num_windows
    ]
    return features, targets
end

function load_graph(filename)
    g = npzread(filename)
    g = SimpleDiGraph(g)
    g = GNNGraph(g)
    return g
end   

forward_model(model, graph, x) = isnothing(graph) ? model(x) : model(graph, x)

function plot_predicted_data(model, graph, features, targets, sensor, subject; stride=3)
    p = plot(xlabel="Time step", ylabel="Normalized brain activity (BOLD)", title="Sensor $(sensor) of subject $(subject)")
    prediction = []
    ground_truth = []
    for i in 1:stride:length(features)
        push!(ground_truth, targets[i][1, sensor, :])
        push!(prediction, forward_model(model, graph, features[i])[1, sensor, :])
    end
    prediction = reduce(vcat, prediction)
    ground_truth = reduce(vcat, ground_truth)
    time = collect(1:length(ground_truth))
    plot!(p, time, ground_truth, color=:blue, label="Ground Truth", lw=2)
    plot!(p, time, prediction, color=:red, label="Prediction", lw=2)
    return p
end
