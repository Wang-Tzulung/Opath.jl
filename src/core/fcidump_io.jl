function _fcidump_int_field(text, label)
    value = tryparse(Int, text)
    value === nothing && throw(ArgumentError("invalid integer for FCIDUMP $label"))
    return value
end

function _fcidump_header_fields(lines)
    text = join(lines, " ")
    fields = Dict{String,String}()
    matches = collect(eachmatch(r"(?i)([a-z][a-z0-9_]*)\s*=", text))
    isempty(matches) && throw(ArgumentError("missing FCIDUMP header fields"))
    isempty(strip(text[1:prevind(text, first(matches).offset)])) ||
        throw(ArgumentError("invalid text before FCIDUMP header fields"))
    for (index, match_result) in enumerate(matches)
        name = uppercase(match_result.captures[1])
        haskey(fields, name) && throw(ArgumentError("duplicate FCIDUMP header field $name"))
        name in ("NORB", "NELEC", "MS2", "ORBSYM", "ISYM", "UHF", "IUHF") ||
            throw(ArgumentError("unsupported FCIDUMP header field $name"))
        first_value = match_result.offset + ncodeunits(match_result.match)
        last_value = index < length(matches) ? prevind(text, matches[index + 1].offset) : lastindex(text)
        value = strip(text[first_value:last_value], [' ', '\t', ',', '\r'])
        isempty(value) && throw(ArgumentError("missing value for FCIDUMP $name"))
        fields[name] = value
    end
    for name in ("NORB", "NELEC", "MS2")
        haskey(fields, name) || throw(ArgumentError("missing FCIDUMP $name"))
    end
    for name in ("IUHF", "UHF")
        lowercase(get(fields, name, "0")) in ("0", "f", ".false.", "false") ||
            throw(ArgumentError("only restricted real spatial FCIDUMP integrals are supported"))
    end
    return fields
end

function _fcidump_spin_counts(M, nelec, ms2, n_up, n_dn)
    M > 0 || throw(ArgumentError("FCIDUMP NORB must be positive"))
    0 <= nelec <= widemul(2, M) || throw(ArgumentError("invalid FCIDUMP NELEC=$nelec for NORB=$M"))
    -nelec <= ms2 <= nelec && iseven(nelec) == iseven(ms2) ||
        throw(ArgumentError("invalid FCIDUMP MS2=$ms2 for NELEC=$nelec"))
    n_up === nothing || n_up isa Integer && 0 <= n_up <= M ||
        throw(ArgumentError("invalid spin-up count n_up=$n_up"))
    n_dn === nothing || n_dn isa Integer && 0 <= n_dn <= M ||
        throw(ArgumentError("invalid spin-down count n_dn=$n_dn"))
    up = if n_up !== nothing
        Int(n_up)
    elseif n_dn !== nothing
        nelec - Int(n_dn)
    else
        Int((widemul(nelec, 1) + ms2) ÷ 2)
    end
    dn = n_dn === nothing ? nelec - up : Int(n_dn)
    0 <= up <= M && 0 <= dn <= M && up == nelec - dn && abs(up - dn) == abs(ms2) ||
        throw(ArgumentError("spin counts ($up, $dn) disagree with NORB=$M, NELEC=$nelec, or MS2=$ms2"))
    return up, dn
end

@inline function _fcidump_pair_index(p::Int, q::Int)::Int
    upper, lower = max(p, q), min(p, q)
    return (upper * (upper - 1)) ÷ 2 + lower
end

function _fcidump_assign_sym!(matrix, seen, i, j, value, line_number)
    key = (max(i, j), min(i, j))
    if key in seen
        matrix[i, j] == value || throw(ArgumentError("conflicting FCIDUMP integral on line $line_number"))
        return
    end
    push!(seen, key)
    matrix[i, j] = matrix[j, i] = value
    return
end

@inline function _fcidump_strip_comment(line)
    comment = findfirst(==('!'), line)
    return strip(comment === nothing ? line : SubString(line, firstindex(line), prevind(line, comment)))
end

function _fcidump_check_matrix_size(n)
    try
        Base.Checked.checked_mul(Base.Checked.checked_mul(n, n), sizeof(Float64))
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError("FCIDUMP matrix dimensions exceed addressable size ($n × $n)"))
    end
    return nothing
end

function _fcidump_diagonal_factors(pair_integrals, M, threshold)
    kept = Tuple{Float64,Int,Int}[]
    discarded = 0.0
    for p in 1:M, q in 1:p
        i = _fcidump_pair_index(p, q)
        value = get(pair_integrals, (i, i), 0.0) * (p == q ? 1 : 2)
        isfinite(value) || throw(ArgumentError("scaled FCIDUMP pair matrix exceeds Float64 range"))
        if abs(value) > threshold
            push!(kept, (value, p, q))
        else
            discarded = hypot(discarded, value)
        end
    end
    sort!(kept; by=entry -> (-abs(entry[1]), entry[1]))
    factors = Matrix{Float64}[]
    weights = Float64[]
    for (value, p, q) in kept
        factor = zeros(Float64, M, M)
        factor[p, q] = factor[q, p] = sqrt(abs(value)) / sqrt(p == q ? 1 : 2)
        push!(factors, factor)
        push!(weights, sign(value))
    end
    return factors, weights, discarded
end

function _fcidump_factorize(pair_integrals, M, threshold)
    isempty(pair_integrals) && return Matrix{Float64}[], Float64[], 0.0
    diagonal = all(pair_integrals) do (key, value)
        key[1] == key[2] || iszero(value)
    end
    if diagonal
        return _fcidump_diagonal_factors(pair_integrals, M, threshold)
    end

    pair_count = M * (M + 1) ÷ 2
    _fcidump_check_matrix_size(pair_count)
    multiplicities = [p == q ? 1 : 2 for p in 1:M for q in 1:p]
    pair_matrix = zeros(Float64, pair_count, pair_count)
    for ((i, j), integral) in pair_integrals
        value = integral * sqrt(multiplicities[i] * multiplicities[j])
        isfinite(value) || throw(ArgumentError("scaled FCIDUMP pair matrix exceeds Float64 range"))
        pair_matrix[j, i] = value
    end
    decomposition = eigen!(Symmetric(pair_matrix, :U))
    all(isfinite, decomposition.values) || throw(ArgumentError("FCIDUMP pair eigenvalues exceed Float64 range"))
    kept = Int[]
    discarded = 0.0
    for (index, value) in enumerate(decomposition.values)
        if abs(value) > threshold
            push!(kept, index)
        else
            discarded = hypot(discarded, value)
        end
    end
    sort!(kept; by=i -> abs(decomposition.values[i]), rev=true)

    factors = Matrix{Float64}[]
    weights = Float64[]
    for index in kept
        eigenvalue = decomposition.values[index]
        factor = Matrix{Float64}(undef, M, M)
        sc = sqrt(abs(eigenvalue))
        @inbounds for p in 1:M, q in 1:p
            pair = _fcidump_pair_index(p, q)
            element = sc * decomposition.vectors[pair, index] / sqrt(multiplicities[pair])
            factor[p, q] = factor[q, p] = element
        end
        push!(factors, factor)
        push!(weights, sign(eigenvalue))
    end
    return factors, weights, discarded
end

"""
    read_fcidump(source; tol_chol=1e-10, n_up=nothing, n_dn=nothing) -> NamedTuple

Read a standard real restricted chemist-notation FCIDUMP file or `IO` stream (optional
verification/interoperability bridge, pure Julia stdlib). Factorizes the 8-fold symmetric
pair matrix by spectral decomposition discarding eigenvalues `|b_a| <= tol_chol`, returning:
`(; ham::ISDFHamiltonian, n_up::Int, n_dn::Int, orbsym::Vector{Int}, isym::Int, discarded_frobenius::Float64)`.
"""
function read_fcidump(io::IO; tol_chol::Real=1.0e-10, n_up=nothing, n_dn=nothing)
    threshold = Float64(tol_chol)
    isfinite(threshold) && threshold >= 0.0 || throw(ArgumentError("tol_chol must be finite and nonnegative"))
    line_number = 0
    header = String[]
    started = false
    terminated = false
    inline_record = ""
    while !eof(io)
        line_number += 1
        line = _fcidump_strip_comment(readline(io))
        isempty(line) && continue
        if !started
            occursin(r"(?i)^&FCI\b", line) || throw(ArgumentError("expected &FCI header"))
            line = replace(line, r"(?i)^&FCI\b" => "")
            started = true
        end
        pieces = split(line, r"(?i)&END\b|/"; limit=2)
        push!(header, String(first(pieces)))
        if length(pieces) == 2
            terminated = true
            inline_record = strip(last(pieces))
            break
        end
    end
    terminated || throw(ArgumentError("unterminated FCIDUMP header"))
    fields = _fcidump_header_fields(header)
    M = _fcidump_int_field(fields["NORB"], "NORB")
    nelec = _fcidump_int_field(fields["NELEC"], "NELEC")
    ms2 = _fcidump_int_field(fields["MS2"], "MS2")
    up, dn = _fcidump_spin_counts(M, nelec, ms2, n_up, n_dn)
    _fcidump_check_matrix_size(M)
    orbsym = haskey(fields, "ORBSYM") ?
        [_fcidump_int_field(token, "ORBSYM") for token in split(replace(fields["ORBSYM"], ',' => ' '))] :
        ones(Int, M)
    length(orbsym) == M || throw(ArgumentError("FCIDUMP ORBSYM must contain NORB=$M entries"))
    isym = _fcidump_int_field(get(fields, "ISYM", "1"), "ISYM")

    H1 = zeros(Float64, M, M)
    seen_h1 = Set{Tuple{Int,Int}}()
    pair_integrals = Dict{Tuple{Int,Int},Float64}()
    core_energy = nothing

    function read_record!(line, number)
        isempty(line) && return
        tokens = split(line)
        length(tokens) == 5 || throw(ArgumentError("expected a real integral on FCIDUMP line $number"))
        value = tryparse(Float64, tokens[1])
        if value === nothing
            value = tryparse(Float64, replace(tokens[1], 'D' => 'E', 'd' => 'e'))
        end
        value !== nothing && isfinite(value) || throw(ArgumentError("invalid value on FCIDUMP line $number"))
        indices = ntuple(i -> tryparse(Int, tokens[i + 1]), Val(4))
        any(isnothing, indices) && throw(ArgumentError("invalid orbital index on FCIDUMP line $number"))
        p, q, r, s = indices
        if 1 <= p <= M && 1 <= q <= M && 1 <= r <= M && 1 <= s <= M
            i, j = _fcidump_pair_index(p, q), _fcidump_pair_index(r, s)
            key = (max(i, j), min(i, j))
            get!(pair_integrals, key, value) == value ||
                throw(ArgumentError("conflicting FCIDUMP integral on line $number"))
        elseif 1 <= p <= M && 1 <= q <= M && r == 0 && s == 0
            _fcidump_assign_sym!(H1, seen_h1, p, q, value, number)
        elseif p == 0 && q == 0 && r == 0 && s == 0
            core_energy === nothing || core_energy == value ||
                throw(ArgumentError("conflicting scalar core energy on FCIDUMP line $number"))
            core_energy = value
        else
            throw(ArgumentError("unsupported orbital indices ($p, $q, $r, $s) on FCIDUMP line $number"))
        end
        return
    end

    read_record!(inline_record, line_number)
    for line in eachline(io)
        line_number += 1
        read_record!(_fcidump_strip_comment(line), line_number)
    end
    core_energy === nothing && throw(ArgumentError("missing FCIDUMP scalar energy record (0 0 0 0)"))

    factors, weights, discarded_frobenius = _fcidump_factorize(pair_integrals, M, threshold)
    ham = ISDFHamiltonian(M, H1, weights, factors, Float64(core_energy), Int[], discarded_frobenius, length(weights))
    return (; ham, n_up=up, n_dn=dn, orbsym, isym, discarded_frobenius)
end

function read_fcidump(path::AbstractString; kwargs...)
    return open(io -> read_fcidump(io; kwargs...), path, "r")
end

function _emit_fcidump(io::IO, H1, integral, E_core, n_up, n_dn, orbsym, isym, tol_write)
    M = size(H1, 1)
    M > 0 && size(H1, 2) == M && issymmetric(H1) && all(isfinite, H1) ||
        throw(ArgumentError("H1 must be a finite symmetric square matrix"))
    isfinite(Float64(E_core)) || throw(ArgumentError("invalid core energy"))
    tw = Float64(tol_write)
    isfinite(tw) && tw >= 0.0 || throw(ArgumentError("tol_write must be finite and nonnegative"))
    n_up isa Integer && n_dn isa Integer && 0 <= n_up <= M && 0 <= n_dn <= M ||
        throw(ArgumentError("spin populations ($n_up, $n_dn) must fit NORB=$M"))
    nelec = Base.Checked.checked_add(Int(n_up), Int(n_dn))
    length(orbsym) == M && all(label -> label isa Integer, orbsym) ||
        throw(ArgumentError("ORBSYM must contain NORB=$M integers"))
    isym isa Integer || throw(ArgumentError("ISYM must be an integer"))
    println(io, " &FCI NORB=$M, NELEC=$nelec, MS2=$(Int(n_up) - Int(n_dn)),")
    println(io, " ORBSYM=", join(orbsym, ","), ",")
    println(io, " ISYM=$isym,")
    println(io, " &END")
    if integral !== nothing
        for p in 1:M, q in 1:p, r in 1:p, s in 1:(r == p ? q : r)
            value = Float64(integral(p, q, r, s))
            isfinite(value) || throw(ArgumentError("nonfinite reconstructed integral at ($p,$q,$r,$s)"))
            abs(value) > tw && @printf(io, "%.17g %d %d %d %d\n", value, p, q, r, s)
        end
    end
    for p in 1:M, q in 1:p
        value = Float64(H1[p, q])
        isfinite(value) || throw(ArgumentError("one-electron integral exceeds Float64 range"))
        abs(value) > tw && @printf(io, "%.17g %d %d 0 0\n", value, p, q)
    end
    @printf(io, "%.17g 0 0 0 0\n", Float64(E_core))
    return nothing
end

"""
    write_fcidump(dest, ham::ISDFHamiltonian, n_up::Integer, n_dn::Integer; orbsym=ones(Int, ham.M), isym=1, tol_write=0.0)
    write_fcidump(dest, H1, ERI, E_core, n_up::Integer, n_dn::Integer; orbsym=ones(Int, size(H1, 1)), isym=1, tol_write=0.0)

Write a real restricted chemist-notation FCIDUMP file or `IO` stream (optional verification
and interoperability bridge, pure Julia stdlib).
"""
function write_fcidump(io::IO, ham::ISDFHamiltonian, n_up::Integer, n_dn::Integer;
                       orbsym=ones(Int, ham.M), isym::Integer=1, tol_write::Real=0.0)
    size(ham.H1) == (ham.M, ham.M) || throw(ArgumentError("H1 dimensions must match the ISDF orbital count"))
    _validate_isdf_factors(ham; require_symmetric=false)
    integral = isempty(ham.lambdas) ? nothing : (p, q, r, s) -> isdf_eri(ham, p, q, r, s)
    return _emit_fcidump(io, ham.H1, integral, ham.E_nn, n_up, n_dn, orbsym, isym, tol_write)
end

function write_fcidump(io::IO, H1::AbstractMatrix{<:Real}, ERI::AbstractArray{<:Real,4},
                       E_core::Real, n_up::Integer, n_dn::Integer;
                       orbsym=ones(Int, size(H1, 1)), isym::Integer=1, tol_write::Real=0.0)
    Base.require_one_based_indexing(H1, ERI)
    M = size(H1, 1)
    size(ERI) == (M, M, M, M) || throw(ArgumentError("ERI must have shape ($M,$M,$M,$M)"))
    for p in 1:M, q in 1:M, r in 1:M, s in 1:M
        value = ERI[p, q, r, s]
        isfinite(Float64(value)) &&
            value == ERI[q, p, r, s] == ERI[p, q, s, r] == ERI[r, s, p, q] ||
            throw(ArgumentError("ERI must be finite and have 8-fold chemist permutation symmetry"))
    end
    integral(p, q, r, s) = ERI[p, q, r, s]
    return _emit_fcidump(io, H1, integral, E_core, n_up, n_dn, orbsym, isym, tol_write)
end

function write_fcidump(path::AbstractString, args...; kwargs...)
    return open(io -> write_fcidump(io, args...; kwargs...), path, "w")
end

const _DF_ISDF_MAGIC = "OAPTHDF1"

function _validate_isdf_factors(ham; require_symmetric::Bool=true)
    length(ham.lambdas) == length(ham.L_ops) ||
        throw(ArgumentError("ISDF weights and factors must have the same length"))
    all(isfinite, ham.lambdas) || throw(ArgumentError("ISDF weights must be finite"))
    for (q, L) in enumerate(ham.L_ops)
        size(L) == (ham.M, ham.M) && all(isfinite, L) ||
            throw(ArgumentError("ISDF factor $q must be a finite $(ham.M) × $(ham.M) matrix"))
        if require_symmetric && !issymmetric(L)
            throw(ArgumentError("ISDF factor $q must be symmetric"))
        end
    end
    return nothing
end

function _validate_df_isdf(ham, n_up, n_dn, format)
    format in (:packed, :raw) || throw(ArgumentError("unknown DF output format $format"))
    M = ham.M
    M > 0 || throw(ArgumentError("DF orbital count must be positive"))
    0 <= n_up <= M && 0 <= n_dn <= M ||
        throw(ArgumentError("DF spin populations ($n_up, $n_dn) must fit M=$M"))
    isfinite(ham.E_nn) || throw(ArgumentError("DF core energy must be finite"))
    size(ham.H1) == (M, M) && all(isfinite, ham.H1) ||
        throw(ArgumentError("DF H1 must be a finite $M × $M matrix"))
    _validate_isdf_factors(ham)
    if format === :raw && !all(weight -> abs(weight - 1.0) <= 1.0e-12, ham.lambdas)
        throw(ArgumentError("raw DF format requires unit weights"))
    end
    return nothing
end

function _df_isdf_symmetrize!(A)
    @inbounds for j in axes(A, 2), i in 1:j-1
        A[i, j] = A[j, i] = _isdf_symmetric_average(A[i, j], A[j, i])
    end
    return A
end

function _df_isdf_write_floats(io, values)
    if ENDIAN_BOM == 0x04030201
        write(io, values)
    else
        for value in values
            write(io, htol(reinterpret(UInt64, value)))
        end
    end
    return nothing
end

function _write_df_isdf(io, ham, n_up, n_dn, format)
    M = ham.M
    format === :packed && write(io, _DF_ISDF_MAGIC)
    for value in (M, Int(n_up), Int(n_dn), length(ham.L_ops))
        write(io, htol(Int64(value)))
    end
    write(io, htol(reinterpret(UInt64, ham.E_nn)))
    H1 = issymmetric(ham.H1) ? ham.H1 : _df_isdf_symmetrize!(copy(ham.H1))
    _df_isdf_write_floats(io, H1)
    if format === :packed
        _df_isdf_write_floats(io, ham.lambdas)
        if !isempty(ham.L_ops)
            packed = Vector{Float64}(undef, M * (M + 1) ÷ 2)
            for L in ham.L_ops
                index = 0
                @inbounds for j in 1:M, i in 1:j
                    index += 1
                    packed[index] = L[i, j]
                end
                _df_isdf_write_floats(io, packed)
            end
        end
    else
        for L in ham.L_ops
            _df_isdf_write_floats(io, L)
        end
    end
    return nothing
end

"""
    write_df_isdf(dest, ham::ISDFHamiltonian, n_up::Integer, n_dn::Integer; format=:packed)

Write little-endian DF integrals to a path or stream. Both formats store full symmetric
`H1`. `:packed` also stores the signed weights and the upper triangle of each factor,
column by column. `:raw` stores full factors and requires unit weights within `1e-12`.
"""
function write_df_isdf(io::IO, ham::ISDFHamiltonian, n_up::Integer, n_dn::Integer;
                       format::Symbol=:packed)
    _validate_df_isdf(ham, n_up, n_dn, format)
    return _write_df_isdf(io, ham, n_up, n_dn, format)
end

function write_df_isdf(path::AbstractString, ham::ISDFHamiltonian, n_up::Integer, n_dn::Integer;
                       format::Symbol=:packed)
    _validate_df_isdf(ham, n_up, n_dn, format)
    return open(io -> _write_df_isdf(io, ham, n_up, n_dn, format), path, "w")
end

@inline _df_isdf_read_int(io) = ltoh(read(io, Int64))

function _df_isdf_read_floats!(io, values, label)
    read!(io, values)
    if ENDIAN_BOM != 0x04030201
        bits = reinterpret(UInt64, values)
        map!(ltoh, bits, bits)
    end
    all(isfinite, values) || throw(ArgumentError("nonfinite $label in DF data"))
    return values
end

function _df_isdf_payload_size(M, naux, format)
    checked_mul = Base.Checked.checked_mul
    checked_add = Base.Checked.checked_add
    try
        full = checked_mul(M, M)
        per_factor = format === :packed ? checked_add(checked_add(full, M) ÷ 2, 1) : full
        words = checked_add(full, checked_mul(naux, per_factor))
        return checked_mul(words, sizeof(Float64))
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError("DF payload size overflows for M=$M and naux=$naux"))
    end
end

function _df_isdf_payload(io, expected)
    # A general IO may be non-seekable. Buffer its actual bytes before trusting header sizes.
    payload, actual = if io isa IOBuffer
        io, bytesavailable(io)
    elseif io isa IOStream && isfile(stat(io))
        io, filesize(io) - position(io)
    else
        data = read(io)
        IOBuffer(data), length(data)
    end
    actual == expected ||
        throw(ArgumentError("DF payload has $actual bytes, expected $expected"))
    return payload
end

"""
    read_df_isdf(source; format=:auto)

Read a DF Hamiltonian from a path or stream. `:auto` detects the packed magic and
otherwise reads legacy raw data. Returns `(; ham, n_up, n_dn, M, naux, E_nn, format)`.
"""
function read_df_isdf(io::IO; format::Symbol=:auto)
    format in (:auto, :packed, :raw) || throw(ArgumentError("unknown DF input format $format"))
    try
        prefix = read(io, 8)
        length(prefix) == 8 || throw(EOFError())
        packed = prefix == codeunits(_DF_ISDF_MAGIC)
        detected = packed ? :packed : :raw
        format in (:auto, detected) ||
            throw(ArgumentError("DF header does not match requested format $format"))
        # In raw files the bytes used for detection are the first Int64 of the header.
        M = packed ? _df_isdf_read_int(io) : ltoh(only(reinterpret(Int64, prefix)))
        n_up = _df_isdf_read_int(io)
        n_dn = _df_isdf_read_int(io)
        naux = _df_isdf_read_int(io)
        E_nn = reinterpret(Float64, ltoh(read(io, UInt64)))
        0 < M <= typemax(Int) || throw(ArgumentError("invalid DF orbital count M=$M"))
        0 <= naux <= typemax(Int) || throw(ArgumentError("invalid DF factor count naux=$naux"))
        0 <= n_up <= M && 0 <= n_dn <= M ||
            throw(ArgumentError("invalid DF spin populations ($n_up, $n_dn) for M=$M"))
        isfinite(E_nn) || throw(ArgumentError("nonfinite core energy in DF header"))
        M, n_up, n_dn, naux = Int(M), Int(n_up), Int(n_dn), Int(naux)
        payload = _df_isdf_payload(io, _df_isdf_payload_size(M, naux, detected))

        H1 = _df_isdf_read_floats!(payload, Matrix{Float64}(undef, M, M), "H1")
        _df_isdf_symmetrize!(H1)
        lambdas = packed ? _df_isdf_read_floats!(payload, Vector{Float64}(undef, naux), "DF weights") :
                          ones(Float64, naux)
        L_ops = Vector{Matrix{Float64}}(undef, naux)
        if packed && naux > 0
            triangle = Vector{Float64}(undef, M * (M + 1) ÷ 2)
            for q in 1:naux
                _df_isdf_read_floats!(payload, triangle, "DF factor $q")
                L = Matrix{Float64}(undef, M, M)
                index = 0
                @inbounds for j in 1:M, i in 1:j
                    index += 1
                    L[i, j] = L[j, i] = triangle[index]
                end
                L_ops[q] = L
            end
        elseif !packed
            for q in 1:naux
                L = _df_isdf_read_floats!(payload, Matrix{Float64}(undef, M, M), "DF factor $q")
                L_ops[q] = _df_isdf_symmetrize!(L)
            end
        end
        eof(payload) || throw(ArgumentError("trailing bytes after DF payload"))
        ham = ISDFHamiltonian(M, H1, lambdas, L_ops, E_nn, Int[], 0.0, naux)
        return (; ham, n_up, n_dn, M, naux, E_nn, format=detected)
    catch err
        err isa EOFError || rethrow()
        throw(ArgumentError("truncated DF header or payload"))
    end
end

function read_df_isdf(path::AbstractString; format::Symbol=:auto)
    return open(io -> read_df_isdf(io; format), path, "r")
end
