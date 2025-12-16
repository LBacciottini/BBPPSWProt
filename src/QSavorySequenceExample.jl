module QSavorySequenceExample

using QuantumSavory

# Create a register net of N registers, each with M qubit slots. Connect them in a chain.
function repeater_chain(N::Int, M::Int)
    registers = [Register(M) for _ in 1:N]
    net = RegisterNet(registers)  # they are in a chain by default
    return net
end



end
