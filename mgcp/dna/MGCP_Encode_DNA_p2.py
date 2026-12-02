import numpy as np
from reedsolo import RSCodec

def binary_to_dna(binary_message):
    # Convert binary message to a DNA sequence
    dna_map = {'00': 'A', '01': 'T', '10': 'C', '11': 'G'}
    return "".join(dna_map["".join(map(str, binary_message[i:i+2]))] for i in range(0, len(binary_message), 2))

def binary_to_decimal_blocks(binary_message, block_length):
    # Ensure the binary message is divisible by block_length
    if len(binary_message) % block_length != 0:
        raise ValueError("The length of the binary message must be divisible by the block length.")
    
    # Group the binary message into blocks of block_length
    blocks = [binary_message[i:i + block_length] for i in range(0, len(binary_message), block_length)]
    
    # Convert each binary block to decimal
    decimal_blocks = [int("".join(map(str, block)), 2) for block in blocks]
    
    return decimal_blocks

def decimal_to_binary_blocks(decimal_list, block_length):
    # Convert each decimal number to binary with fixed block length
    return [f"{x:0{block_length}b}" for x in decimal_list]

def MGCP_Encode_DNA_p2(u, l, c1, codebook, check_parity_mode="protected", c2=1):
    """MGC+ DNA encoder, marker period 2.
    check_parity_mode:
      "protected"   (default here) - the c2 check-parity symbol is removed from the stream and sent
                    as a codeword of the check-parity codebook appended at the end;
      "unprotected" - the check-parity symbols stay in the stream as ordinary blocks, marked like the
                    other blocks (no marker after the final block), protected by the RS code only.
    c2: number of check-parity symbols (default 1). Values other than 1 are only allowed in
        "unprotected" mode.
    """
    # Original calculations for block sizes and Reed-Solomon encoding
    k = len(u)
    if c2 < 1:
        raise ValueError(f"c2 (number of check parities) must be at least 1, got {c2}.")
    if c2 != 1 and check_parity_mode != "unprotected":
        raise ValueError("c2 (number of check parities) other than 1 requires check_parity_mode='unprotected'.")
    K = int(np.ceil(k / l))
    N = K + c1 + c2
    q = 2**l

    U = binary_to_decimal_blocks(u, l)
    rsEncoder = RSCodec((c1 + c2), c_exp=l)
    X = list(rsEncoder.encode(U))

    # Step 4: Convert RS-encoded blocks back to binary
    x_blocks = decimal_to_binary_blocks(X, l)

    # Flatten the binary blocks into a single binary array (optional)
    x = [int(bit) for block in x_blocks for bit in block]

    if check_parity_mode == "unprotected":
        # The check parities stay in the stream as blocks K+c1 .. K+c1+c2-1 (no codebook tail).
        # A marker follows every 2nd block, check blocks included, except after the final block:
        # the end of the sequence anchors it.
        dna_msg = binary_to_dna(x)
        marker = 'AC'
        block_size = l // 2
        num_blocks = K + c1 + c2
        out = ''
        for i in range(num_blocks):
            out += dna_msg[i * block_size:(i + 1) * block_size]
            if (i + 1) % 2 == 0 and i < num_blocks - 1:
                out += marker
        return out, len(out), N, K, q, U, X

    # Step 6: Extract check parity and modify x
    check_par = x[-c2*l:]
    x = x[:-c2*l]

    # Step 7: Convert to DNA sequence
    dna_msg = binary_to_dna(x)

    # Step 8: Add DNA-based markers after each block
    msg_withMarker = ''
    marker = 'AC'  # DNA marker
    block_size = l // 2  # Each block in DNA corresponds to l/2 bases

    for i in range(K + c1):
        block_start = i * block_size
        block_end = block_start + block_size
        block = dna_msg[block_start:block_end]
        msg_withMarker += block

        # Add marker after every two blocks
        if (i + 1) % 2 == 0:
            msg_withMarker += marker

    # Append check parity as DNA
    decimal_index = int("".join(str(b) for b in check_par), 2)

    # Make sure codebook is 0-indexed in Python
    if decimal_index >= len(codebook):
        raise ValueError(f"Decimal index {decimal_index} exceeds codebook size {len(codebook)}")

    parity_dna = codebook[decimal_index]
    msg_withMarker += parity_dna

    # Final DNA sequence output
    x = msg_withMarker
    n = len(x)

    return x, n, N, K, q, U, X