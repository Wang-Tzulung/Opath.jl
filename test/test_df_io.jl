using Test
using Opath

@testset "DF binary I/O" begin
    core = Opath.Core
    M, n_up, n_dn = 10, 1, 1
    H1 = [i == j ? i / 8 : (i + j) / 128 for i in 1:M, j in 1:M]
    factors = [
        [(i + j) / 128 for i in 1:M, j in 1:M],
        [(i == j ? i : -i * j) / 128 for i in 1:M, j in 1:M],
        [(i + j + i * j) / 256 for i in 1:M, j in 1:M],
    ]
    E_nn = 0.25
    make_ham(weights; h1=H1, modes=factors, core_energy=E_nn) =
        core.ISDFHamiltonian(M, h1, weights, modes, core_energy, Int[], 0.0, length(weights))
    signed_ham = make_ham([0.75, -0.5, 1.25])
    unit_ham = make_ham(ones(3))

    function check_round_trip(decoded, original, format)
        @test (decoded.M, decoded.n_up, decoded.n_dn, decoded.naux, decoded.E_nn, decoded.format) ==
              (M, n_up, n_dn, length(original.L_ops), E_nn, format)
        @test decoded.ham.M == original.M
        @test decoded.ham.M_aux == length(original.L_ops)
        @test isequal(decoded.ham.H1, original.H1)
        @test isequal(decoded.ham.L_ops, original.L_ops)
        @test isequal(decoded.ham.lambdas, original.lambdas)
        @test decoded.ham.E_nn === original.E_nn
        @test all(core.isdf_eri(decoded.ham, p, q, r, s) === core.isdf_eri(original, p, q, r, s)
                  for p in 1:M, q in 1:M, r in 1:M, s in 1:M)
        original_energy = core.solve_fci_isdf(original, n_up, n_dn).energy
        decoded_energy = core.solve_fci_isdf(decoded.ham, n_up, n_dn).energy
        energy_error = abs(original_energy - decoded_energy)
        @test energy_error < 1e-13
        @info "DF FCI round-trip" format energy_error
    end

    @testset "Packed, raw and automatic detection" begin
        mktempdir() do dir
            packed = joinpath(dir, "packed.df")
            raw = joinpath(dir, "raw.df")
            core.write_df_isdf(packed, signed_ham, n_up, n_dn)
            core.write_df_isdf(raw, unit_ham, n_up, n_dn; format=:raw)
            @test filesize(packed) == 48 + 8 * (M^2 + 3 + 3 * (M * (M + 1) ÷ 2))
            @test filesize(raw) == 40 + 8 * (M^2 + 3 * M^2)
            @test filesize(packed) < filesize(raw)
            @test core.read_df_isdf(packed; format=:packed).format === :packed
            @test core.read_df_isdf(raw; format=:raw).format === :raw
            check_round_trip(core.read_df_isdf(packed), signed_ham, :packed)
            check_round_trip(core.read_df_isdf(raw), unit_ham, :raw)
            @test_throws ArgumentError core.read_df_isdf(packed; format=:raw)
            @test_throws ArgumentError core.read_df_isdf(raw; format=:packed)
            @test_throws ArgumentError core.write_df_isdf(raw, signed_ham, n_up, n_dn; format=:raw)
            @test core.read_df_isdf(raw).ham.lambdas == unit_ham.lambdas

            # An independently decoded packed factor verifies upper-triangle order.
            open(packed) do io
                @test String(read(io, 8)) == "OAPTHDF1"
                @test ntuple(_ -> ltoh(read(io, Int64)), 4) == (M, n_up, n_dn, 3)
                read_float() = reinterpret(Float64, ltoh(read(io, UInt64)))
                @test read_float() === E_nn
                @test [read_float() for _ in 1:M^2] == vec(H1)
                @test [read_float() for _ in 1:3] == signed_ham.lambdas
                @test [read_float() for _ in 1:(M * (M + 1) ÷ 2)] ==
                      [factors[1][i, j] for j in 1:M for i in 1:j]
            end

            bytes = read(raw)
            preamble = UInt8[0x01, 0x02]
            stream = IOBuffer(vcat(preamble, bytes))
            skip(stream, length(preamble))
            @test core.read_df_isdf(stream).ham.L_ops == factors

            stream = Base.BufferStream()
            write(stream, bytes)
            closewrite(stream)
            @test core.read_df_isdf(stream).format === :raw

            write(joinpath(dir, "short.df"), bytes[1:end-1])
            @test_throws ArgumentError core.read_df_isdf(joinpath(dir, "short.df"))
            write(joinpath(dir, "long.df"), vcat(bytes, 0x00))
            @test_throws ArgumentError core.read_df_isdf(joinpath(dir, "long.df"))
        end
    end

    @testset "Legacy bytes and symmetrization" begin
        stream = PipeBuffer()
        foreach(value -> write(stream, htol(Int64(value))), (2, 1, 0, 2))
        maximum = floatmax(Float64)
        for value in (E_nn, 0.0, 2.0, 4.0, 0.0, 0.0, maximum, maximum, 0.0, 1.0, 2.0, 6.0, 3.0)
            write(stream, htol(reinterpret(UInt64, value)))
        end
        data = core.read_df_isdf(stream)
        @test (data.format, data.M, data.n_up, data.n_dn, data.naux) == (:raw, 2, 1, 0, 2)
        @test data.ham.H1 == [0.0 3.0; 3.0 0.0]
        @test data.ham.L_ops == [[0.0 maximum; maximum 0.0], [1.0 4.0; 4.0 3.0]]
        @test data.ham.lambdas == [1.0, 1.0]

        asymmetric = copy(H1)
        asymmetric[1, 2] = 4.0
        asymmetric[2, 1] = 2.0
        ham = make_ham([1.0 + 5e-13, 1.0, 1.0]; h1=asymmetric)
        stream = IOBuffer()
        core.write_df_isdf(stream, ham, n_up, n_dn; format=:raw)
        reloaded = core.read_df_isdf(seekstart(stream)).ham
        @test reloaded.lambdas == ones(3)
        @test reloaded.H1[1, 2] == reloaded.H1[2, 1] == 3.0
        @test asymmetric[1, 2] == 4.0

        for format in (:packed, :raw)
            stream = IOBuffer()
            ham = make_ham(Float64[]; modes=Matrix{Float64}[])
            core.write_df_isdf(stream, ham, 0, M; format)
            data = core.read_df_isdf(seekstart(stream); format)
            @test (data.n_up, data.n_dn, data.naux) == (0, M, 0)
            @test isempty(data.ham.lambdas) && isempty(data.ham.L_ops)
            @test data.ham.H1 == H1
        end
    end

    @testset "Invalid DF data" begin
        stream = IOBuffer()
        core.write_df_isdf(stream, signed_ham, n_up, n_dn)
        bytes = take!(stream)
        for length in (0, 7, 8, 47, 48, length(bytes) - 1)
            @test_throws ArgumentError core.read_df_isdf(IOBuffer(bytes[1:length]))
        end
        @test_throws ArgumentError core.read_df_isdf(IOBuffer(vcat(bytes, 0x00)))
        invalid_magic = copy(bytes)
        invalid_magic[1] = 0x00
        @test_throws ArgumentError core.read_df_isdf(IOBuffer(invalid_magic))
        @test_throws ArgumentError core.read_df_isdf(IOBuffer(bytes); format=:unknown)

        for (offset, value) in ((8, Int64(0)), (8, typemax(Int64)),
                                (16, Int64(-1)), (24, Int64(M + 1)),
                                (32, Int64(-1)), (32, typemax(Int64)),
                                (40, Inf), (48, NaN), (48 + 8M^2, Inf),
                                (48 + 8(M^2 + 3), NaN))
            corrupt = IOBuffer(copy(bytes); read=true, write=true)
            seek(corrupt, offset)
            write(corrupt, htol(reinterpret(UInt64, value)))
            @test_throws ArgumentError core.read_df_isdf(seekstart(corrupt))
        end

        @test_throws ArgumentError core.write_df_isdf(IOBuffer(), signed_ham, -1, n_dn)
        @test_throws ArgumentError core.write_df_isdf(IOBuffer(), signed_ham, n_up, M + 1)
        @test_throws ArgumentError core.write_df_isdf(IOBuffer(), signed_ham, n_up, n_dn; format=:unknown)
        @test_throws ArgumentError core.write_df_isdf(IOBuffer(), make_ham([1.0, 1.0]), n_up, n_dn)
        @test_throws ArgumentError core.write_df_isdf(IOBuffer(), make_ham([1.0, NaN, 1.0]), n_up, n_dn)
        @test_throws ArgumentError core.write_df_isdf(IOBuffer(), make_ham(ones(3); core_energy=Inf), n_up, n_dn)
        bad_h1 = copy(H1)
        bad_h1[1, 1] = NaN
        @test_throws ArgumentError core.write_df_isdf(IOBuffer(), make_ham(ones(3); h1=bad_h1), n_up, n_dn)
        bad_mode = copy(factors[1])
        bad_mode[1, 2] = 0.0
        @test_throws ArgumentError core.write_df_isdf(IOBuffer(), make_ham([1.0]; modes=[bad_mode]), n_up, n_dn)
        bad_mode[2, 1] = bad_mode[1, 2]
        bad_mode[2, 2] = Inf
        @test_throws ArgumentError core.write_df_isdf(IOBuffer(), make_ham([1.0]; modes=[bad_mode]), n_up, n_dn)
    end
end

@testset "FCIDUMP empty and diagonal pair matrices" begin
    core = Opath.Core
    header = " &FCI NORB=2, NELEC=1, MS2=1 /\n"
    only_one_body = header * "! comment\n-1.5 1 1 0 0\n0.25 0 0 0 0\n"
    empty_eri = core.read_fcidump(IOBuffer(only_one_body))
    @test isempty(empty_eri.ham.L_ops)
    @test empty_eri.discarded_frobenius == 0.0
    @test empty_eri.ham.H1 == [-1.5 0.0; 0.0 0.0]
    stream = IOBuffer()
    core.write_fcidump(stream, empty_eri.ham, 1, 0)
    @test core.read_fcidump(seekstart(stream)).ham.H1 == empty_eri.ham.H1

    diagonal_eri = core.read_fcidump(IOBuffer(only_one_body *
        "4.0D0 1 1 1 1\n-0.5 2 1 2 1\n-0.5 1 2 2 1\n0.125 2 2 2 2\n0.0 2 2 1 1\n");
        tol_chol=0.25)
    H = diagonal_eri.ham
    @test H.lambdas == [1.0, -1.0]
    @test core.isdf_eri(H, 1, 1, 1, 1) == 4.0
    @test core.isdf_eri(H, 1, 2, 2, 1) ≈ -0.5
    @test core.isdf_eri(H, 1, 1, 2, 2) == 0.0
    @test diagonal_eri.discarded_frobenius == 0.125
    stream = IOBuffer()
    core.write_fcidump(stream, H, 1, 0)
    restored = core.read_fcidump(seekstart(stream)).ham
    @test all(core.isdf_eri(restored, p, q, r, s) ≈ core.isdf_eri(H, p, q, r, s)
              for p in 1:2, q in 1:2, r in 1:2, s in 1:2)
    @test_throws ArgumentError core.read_fcidump(IOBuffer(only_one_body *
        "-0.5 2 1 2 1\n-0.6 1 2 1 2\n"))
    @test_throws ArgumentError core.read_fcidump(IOBuffer(header * "1 1 1 1 1\n"))
    @test_throws ArgumentError core.read_fcidump(IOBuffer(
        " &FCI NORB=$(typemax(Int)), NELEC=0, MS2=0 /\n0 0 0 0 0\n"))
    largest = floatmax(Float64)
    @test_throws ArgumentError core.read_fcidump(IOBuffer(only_one_body *
        "$largest 1 1 1 1\n$largest 2 2 1 1\n$largest 2 2 2 2\n"))

    # Individual factors can be asymmetric while their signed sum gives symmetric ERIs.
    asymmetric_mode = [1.0 0.0; 0.5 0.0]
    canceled = core.ISDFHamiltonian(2, H.H1, [1.0, -1.0], [asymmetric_mode, asymmetric_mode],
                                    H.E_nn, Int[], 0.0, 2)
    stream = IOBuffer()
    core.write_fcidump(stream, canceled, 1, 0)
    @test isempty(core.read_fcidump(seekstart(stream)).ham.L_ops)

    coupled_mode = [1.0 0.25; 0.25 0.5]
    coupled = core.ISDFHamiltonian(2, H.H1, [1.0], [coupled_mode], H.E_nn, Int[], 0.0, 1)
    stream = IOBuffer()
    core.write_fcidump(stream, coupled, 1, 0)
    read_back = core.read_fcidump(seekstart(stream)).ham
    @test all(abs(core.isdf_eri(read_back, p, q, r, s) - core.isdf_eri(coupled, p, q, r, s)) < 1e-13
              for p in 1:2, q in 1:2, r in 1:2, s in 1:2)
end
