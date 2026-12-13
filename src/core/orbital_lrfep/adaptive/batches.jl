# Assign draws in sample order and commit only completed batches.

function _lrfep_seeded_chunks!(run_chunk!::F, scr, seeds, cursor, n, chunk, buffers) where {F}
    replays = fallbacks = 0
    while true
        lo = atomic_add!(cursor, chunk)
        lo > n && break
        nr, nf = run_chunk!(scr, seeds, lo:min(lo + chunk - 1, n), buffers)
        replays += nr
        fallbacks += nf
    end
    return replays, fallbacks
end

function _lrfep_commit_microbatches!(run_microbatch!::F, acc, targets, batch_paths, nmax, deadline_ns) where {F}
    buffers = map(v -> similar(v, nmax), targets)
    completed = 0
    while completed < batch_paths && time_ns() < deadline_ns
        n = min(nmax, batch_paths - completed)
        replays, fallbacks = run_microbatch!(buffers, n)
        # Publish all coarse/fine endpoints only after every path has finished.
        for (target, buffer) in zip(targets, buffers)
            append!(target, @view buffer[1:n])
        end
        acc.udv_replay_count += replays
        acc.endpoint_fallback_count += fallbacks
        completed += n
    end
    return acc
end

function _lrfep_adaptive_microbatches!(run_chunk!::F, make_scratch::S, acc, targets,
    batch_paths, rng, deadline_ns, micro_cap) where {F,S}
    nmax = min(batch_paths, micro_cap)
    nmax > 0 && time_ns() < deadline_ns || return acc
    if nthreads() == 1 || batch_paths < 4
        scr = make_scratch()
        return _lrfep_commit_microbatches!(acc, targets, batch_paths, nmax, deadline_ns) do buffers, n
            run_chunk!(scr, nothing, 1:n, buffers)
        end
    end

    nt = min(nthreads(), nmax)
    scratches = [make_scratch() for _ in 1:nt]
    seeds = Vector{UInt64}(undef, nmax)
    tasks = Vector{Task}(undef, nt)
    cursor = Atomic{Int}(1)
    return _lrfep_with_single_blas() do
        _lrfep_commit_microbatches!(acc, targets, batch_paths, nmax, deadline_ns) do buffers, n
            # Assign seeds in sample order before allowing workers to claim indices.
            @inbounds for i in 1:n
                seeds[i] = rand(rng, UInt64)
            end
            chunk = clamp(cld(n, 8 * nt), 1, 8)
            cursor[] = 1
            @sync for i in 1:min(nt, n)
                tasks[i] = Threads.@spawn _lrfep_seeded_chunks!(
                    run_chunk!, scratches[i], seeds, cursor, n, chunk, buffers)
            end
            replays = fallbacks = 0
            for i in 1:min(nt, n)
                nr, nf = fetch(tasks[i])::Tuple{Int,Int}
                replays += nr
                fallbacks += nf
            end
            return replays, fallbacks
        end
    end
end
