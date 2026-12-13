using Opath

# Half-filled Hubbard dimer in a fixed, orthonormal site basis (Hartree).
function dimer_engine(t=1.0, U=4.0)
    h = [0.0 -t; -t 0.0]
    sites = [[1.0 0.0; 0.0 0.0], [0.0 0.0; 0.0 1.0]]
    return opath_engine(ISDFHamiltonian(h, [U, U], sites), 1, 1)
end
