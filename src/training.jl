using Graphs, GraphNeuralNetworks, NPZ, LinearAlgebra, Flux, Statistics, Plots

include(joinpath(@__DIR__, "utils.jl"))

const PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
const DEFAULT_DATA_DIR = joinpath(PROJECT_ROOT, "data", "resting-state")
const DEFAULT_GRAPH_PATH = joinpath(PROJECT_ROOT, "data", "graph.npy")

accuracy(ŷ, y) = 1 - (LinearAlgebra.norm(y - ŷ) / (LinearAlgebra.norm(y) + 0.01))
loss_function(ŷ, y) = Flux.huber_loss(ŷ, y)

@kwdef mutable struct Args
    η::Float64 = 0.00001
    epochs::Int = 100
    usecuda::Bool = false
    infotime::Int = 1
    model_kind::Symbol = :gnn
    n_subjects::Union{Nothing, Int} = 5
    train_windows::Union{Nothing, Int} = 1000
    train_ratio::Float64 = 0.84
    num_timesteps::Int = 3
    hidden_dim::Int = 64
    dropout::Float64 = 0.2
    data_dir::String = DEFAULT_DATA_DIR
    graph_path::String = DEFAULT_GRAPH_PATH
    plot_subjects::Int = 2
end

struct RecurrentBaseline
    rnn
    readout
    num_nodes::Int
end

Flux.@functor RecurrentBaseline

function (model::RecurrentBaseline)(x)
    outputs = [
        model.readout(model.rnn(x[1, :, t]))
        for t in axes(x, 3)
    ]
    return reshape(reduce(hcat, outputs), 1, model.num_nodes, length(outputs))
end

function recurrent_baseline(num_nodes; hidden_dim=64)
    return RecurrentBaseline(
        GRU(num_nodes => hidden_dim),
        Dense(hidden_dim, num_nodes),
        num_nodes,
    )
end

function mlp_baseline(num_nodes, num_timesteps; hidden_dim=128, dropout=0.2)
    input_dim = num_nodes * num_timesteps
    return Chain(
        x -> vec(x),
        Dense(input_dim, hidden_dim, relu),
        Dropout(dropout),
        Dense(hidden_dim, max(hidden_dim ÷ 2, 1), relu),
        Dropout(dropout),
        Dense(max(hidden_dim ÷ 2, 1), input_dim),
        y -> reshape(y, 1, num_nodes, num_timesteps),
    )
end

function graph_baseline(; hidden_dim=64, dropout=0.2)
    return GNNChain(
        TGCN(1 => hidden_dim),
        Dense(hidden_dim, max(hidden_dim ÷ 2, 1), relu),
        Dropout(dropout),
        Dense(max(hidden_dim ÷ 2, 1), max(hidden_dim ÷ 4, 1), relu),
        Dropout(dropout),
        Dense(max(hidden_dim ÷ 4, 1), 1),
    )
end

function build_model(kind, num_nodes, num_timesteps; hidden_dim=64, dropout=0.2)
    kind = Symbol(kind)
    if kind in (:gnn, :tgcn, :graph)
        return graph_baseline(; hidden_dim=hidden_dim, dropout=dropout), true
    elseif kind in (:rnn, :recurrent, :gru)
        return recurrent_baseline(num_nodes; hidden_dim=hidden_dim), false
    elseif kind in (:mlp, :dense)
        return mlp_baseline(num_nodes, num_timesteps; hidden_dim=hidden_dim, dropout=dropout), false
    else
        error("Unknown model kind: $(kind). Use :gnn, :rnn, or :mlp.")
    end
end

function parse_bool(x)
    lowercase(String(x)) in ("1", "true", "yes", "y", "on")
end

function parse_optional_int(x)
    value = lowercase(strip(String(x)))
    value in ("all", "nothing", "none", "") && return nothing
    return parse(Int, value)
end

function args_from_env()
    return (
        η=parse(Float64, get(ENV, "LR", "0.00001")),
        epochs=parse(Int, get(ENV, "EPOCHS", "100")),
        usecuda=parse_bool(get(ENV, "USE_CUDA", "false")),
        infotime=parse(Int, get(ENV, "INFOTIME", "1")),
        model_kind=Symbol(lowercase(get(ENV, "MODEL_KIND", "gnn"))),
        n_subjects=parse_optional_int(get(ENV, "NUM_SUBJECTS", "5")),
        train_windows=parse_optional_int(get(ENV, "TRAIN_WINDOWS", "1000")),
        train_ratio=parse(Float64, get(ENV, "TRAIN_RATIO", "0.84")),
        num_timesteps=parse(Int, get(ENV, "NUM_TIMESTEPS", "3")),
        hidden_dim=parse(Int, get(ENV, "HIDDEN_DIM", "64")),
        dropout=parse(Float64, get(ENV, "DROPOUT", "0.2")),
        data_dir=get(ENV, "DATA_DIR", DEFAULT_DATA_DIR),
        graph_path=get(ENV, "GRAPH_PATH", DEFAULT_GRAPH_PATH),
        plot_subjects=parse(Int, get(ENV, "PLOT_SUBJECTS", "2")),
    )
end

function subject_id(path)
    matched = match(r"^_?(.+)_timeseries\.npy$", basename(path))
    return isnothing(matched) ? splitext(basename(path))[1] : matched.captures[1]
end

function subject_files(data_dir; n_subjects=5)
    files = sort(filter(path -> endswith(path, "_timeseries.npy"), readdir(data_dir; join=true)))
    isempty(files) && error("No *_timeseries.npy files found in $(data_dir).")
    if !isnothing(n_subjects)
        files = files[1:min(n_subjects, length(files))]
    end
    return files
end

function split_index(num_samples; train_windows=1000, train_ratio=0.84)
    num_samples > 1 || error("Need at least 2 windows to create train/test splits.")
    if isnothing(train_windows)
        return clamp(floor(Int, num_samples * train_ratio), 1, num_samples - 1)
    end
    return clamp(train_windows, 1, num_samples - 1)
end

function load_subject(path; num_timesteps=3, train_windows=1000, train_ratio=0.84)
    timeseries = Float32.(Z_score_normalization(npzread(path)))
    features, targets = create_features_targets(timeseries; num_timesteps)
    split_at = split_index(length(features); train_windows, train_ratio)
    return (
        id=subject_id(path),
        features=features,
        targets=targets,
        train_features=features[1:split_at],
        train_targets=targets[1:split_at],
        test_features=features[split_at+1:end],
        test_targets=targets[split_at+1:end],
        train=collect(zip(features[1:split_at], targets[1:split_at])),
        test=collect(zip(features[split_at+1:end], targets[split_at+1:end])),
    )
end

function load_dataset(args)
    files = subject_files(args.data_dir; n_subjects=args.n_subjects)
    subjects = [
        load_subject(
            path;
            num_timesteps=args.num_timesteps,
            train_windows=args.train_windows,
            train_ratio=args.train_ratio,
        )
        for path in files
    ]
    num_nodes = size(subjects[1].features[1], 2)
    return subjects, num_nodes
end

reset_model!(model) = Flux.reset!(model)
reset_model!(model::RecurrentBaseline) = Flux.reset!(model.rnn)

scalar(x) = Float64(Flux.cpu(x))

function training_device(usecuda)
    if usecuda
        try
            @eval import CUDA
            if @eval CUDA.functional()
                @info "Training on GPU"
                return gpu
            end
            @info "CUDA is not functional; training on CPU"
        catch err
            @warn "CUDA could not be loaded; training on CPU" exception = (err, catch_backtrace())
        end
    else
        @info "Training on CPU"
    end
    return cpu
end

function evaluate(model, subjects, graph, split_name, device)
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for subject in subjects
        reset_model!(model)
        for (x_cpu, y_cpu) in getproperty(subject, split_name)
            x, y = device(x_cpu), device(y_cpu)
            ŷ = forward_model(model, graph, x)
            total_loss += scalar(loss_function(ŷ, y))
            total_acc += scalar(accuracy(ŷ, y))
            n += 1
        end
    end
    return (; loss=total_loss / n, acc=total_acc / n)
end

function train(model, train_subjects, test_subjects, graph; kws...)
    args = Args(; kws...)
    device = training_device(args.usecuda)

    graph = isnothing(graph) ? nothing : device(graph)
    model = device(model)
    opt = Flux.setup(OptimiserChain(WeightDecay(), Adam(args.η)), model)

    for epoch in 1:args.epochs
        for subject in train_subjects
            reset_model!(model)
            for (x_cpu, y_cpu) in subject.train
                x, y = device(x_cpu), device(y_cpu)
                grads = Flux.gradient(model) do model
                    ŷ = forward_model(model, graph, x)
                    loss_function(ŷ, y)
                end
                Flux.update!(opt, model, grads[1])
            end
        end

        if epoch % args.infotime == 0
            train_metrics = evaluate(model, train_subjects, graph, :train, device)
            test_metrics = evaluate(model, test_subjects, graph, :test, device)
            println(
                "Epoch: $(epoch), ",
                "Loss: $(round(train_metrics.loss, digits=5)), ",
                "Train Acc: $(round(train_metrics.acc, digits=5)), ",
                "Test Acc: $(round(test_metrics.acc, digits=5))",
            )
        end
    end
    return cpu(model)
end

function run_training(; kws...)
    args = Args(; args_from_env()..., kws...)
    subjects, num_nodes = load_dataset(args)
    model, uses_graph = build_model(
        args.model_kind,
        num_nodes,
        args.num_timesteps;
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )
    graph = uses_graph ? load_graph(args.graph_path) : nothing

    println(
        "Training $(args.model_kind) on $(length(subjects)) subject(s), ",
        "$(length(subjects[1].train)) train windows/subject, ",
        "$(length(subjects[1].test)) test windows/subject.",
    )

    model = train(
        model,
        subjects,
        subjects,
        graph;
        η=args.η,
        epochs=args.epochs,
        usecuda=args.usecuda,
        infotime=args.infotime,
    )

    graph = isnothing(graph) ? nothing : cpu(graph)
    for subject in subjects[1:min(args.plot_subjects, length(subjects))]
        reset_model!(model)
        display(plot_predicted_data(model, graph, subject.test_features, subject.test_targets, 60, subject.id))
    end

    return (; model, graph, subjects, args)
end

results = run_training()
