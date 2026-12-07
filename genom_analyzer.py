# CMPE 300 - Project 2
# 2021400057 Doruk Okur
# 2024400000 Ege Basat Bağcılar

import argparse
import sys

from mpi4py import MPI


WORK = 1
RESULT = 2
STOP = 3
SETUP = 4


def read_inputs(seq_path, motif_path):
    sequences = []
    with open(seq_path) as seq_file:
        for line in seq_file:
            # Split only at the ID. Spaces inside the DNA belong to the raw sequence.
            fields = line.split(maxsplit=1)
            if fields:
                sequences.append(fields[1].strip() if len(fields) == 2 else "")

    with open(motif_path) as motif_file:
        motifs = [line.strip().upper() for line in motif_file if line.strip()]
    if not motifs:
        raise ValueError("The motif file is empty.")
    for motif in motifs:
        if len(motif) != len(motifs[0]) or any(base not in "ACGT" for base in motif):
            raise ValueError("Motifs must have equal length and contain only A, C, G and T.")
    return sequences, motifs


def clean_sequence(raw):
    return "".join(base for base in raw.upper() if base in "ACGT")

# fingerprint() calculates the fingerprint vector for a given sequence. 
# This calculation is done by comparing motif strings against n-length substrings 
# of the sequences where n is the length of the motif string
def fingerprint(sequence, motifs):
    counts = []
    for motif in motifs:
        matches = 0
        # Move one base at a time so overlapping matches are counted too.
        for start in range(len(sequence) - len(motif) + 1):
            differences = 0
            for offset, base in enumerate(motif):
                if sequence[start + offset] != base:
                    differences += 1
                    if differences == 2:
                        break
            if differences <= 1:
                matches += 1
        counts.append(matches)
    return counts


def add_fingerprint(counts, tmf, sp):
    for j, count in enumerate(counts):
        tmf[j] += count
        if count > 0:
            sp[j] += 1  # Each organism contributes at most once per motif.


def task_pool_manager(comm, sequences, motif_count):
    # init global tmf and sp arrays 
    tmf = [0] * motif_count
    sp = [0] * motif_count
    next_seq = 0
    # give one sequence to each worker, stop when there aren't any left.
    for worker in range(1, comm.Get_size()):
        if next_seq < len(sequences):
            comm.send(sequences[next_seq], dest=worker, tag=WORK)
            next_seq += 1
        else:
            comm.send(None, dest=worker, tag=STOP)

    # The reply tells us which worker is free for the next organism.
    status = MPI.Status()
    # wait for a finished worker and assign the the next sequence if any sequence left to process.
    # this loop guarantees all sequences will get processed since we receive worker output for len(sequences) times.
    # next_seq index guarantees no more than len(sequences)-many sequences will get sent to workers.
    for _ in range(len(sequences)):
        counts = comm.recv(source=MPI.ANY_SOURCE, tag=RESULT, status=status)
        worker = status.Get_source()
        if next_seq < len(sequences):
            comm.send(sequences[next_seq], dest=worker, tag=WORK)
            next_seq += 1
        else:
            comm.send(None, dest=worker, tag=STOP)
        add_fingerprint(counts, tmf, sp)
    return tmf, sp


def task_pool_worker(comm, motifs):
    status = MPI.Status()
    while True:
        raw = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
        if status.Get_tag() == STOP:
            return
        counts = fingerprint(clean_sequence(raw), motifs)
        comm.send(counts, dest=0, tag=RESULT)

# this function covers both pattern 2 and pattern 3 since it implements n-many independent pipeline 
# structure where n=1 for pattern 2.
def pipeline_manager(comm, sequences, motif_count):
    # One pipeline uses ranks 1, 2, 3. The next uses 4, 5, 6, and so on.
    num_pipelines = (comm.Get_size() - 1) // 3
    block_size, remainder = divmod(len(sequences), num_pipelines)
    blocks = []
    chunk_sizes = []
    rounds = 0
    start = 0
    for pipe in range(num_pipelines):
        # size indicates how many sequences will be sent to this pipeline in total
        size = block_size + (1 if pipe < remainder else 0)
        blocks.append(sequences[start:start + size])
        # if there are too many sequences with not so many pipelines, 
        # the maximum sequences to be sent to a pipeline in one round is capped to 10.
        chunk_size = max(1, size // 10)
        chunk_sizes.append(chunk_size)
        # take ceiling(size / chunk_size) so that the last reaminder chunk gets sent.
        # note that rounds calculation is made for every pipeline because the size differs by one for different pipelines.
        rounds = max(rounds, (size + chunk_size - 1) // chunk_size)
        start += size

    # Send one chunk per pipeline each round so all pipelines can start early.
    # A block with fewer than ten organisms uses one organism per chunk.
    for round_no in range(rounds):
        for pipe, block in enumerate(blocks):
            size = chunk_sizes[pipe]
            offset = round_no * size
            if offset < len(block):
                comm.send(block[offset:offset + size], dest=1 + 3 * pipe, tag=WORK)

    for pipe in range(num_pipelines):
        comm.send(None, dest=1 + 3 * pipe, tag=STOP)

    tmf = [0] * motif_count
    sp = [0] * motif_count
    for pipe in range(num_pipelines):
        block_tmf, block_sp = comm.recv(source=3 + 3 * pipe, tag=RESULT)
        for j in range(motif_count):
            tmf[j] += block_tmf[j]
            sp[j] += block_sp[j]
    return tmf, sp


def pipeline_worker(comm, rank, motifs):
    #determine pipeline stage of a worker by its rank
    stage = (rank - 1) % 3 + 1
    previous = 0 if stage == 1 else rank - 1
    # init output arrays
    tmf = [0] * len(motifs)
    sp = [0] * len(motifs)
    status = MPI.Status()

    while True:
        # the worker receives the output chunk from the previous stage
        chunk = comm.recv(source=previous, tag=MPI.ANY_TAG, status=status)
        if status.Get_tag() == STOP:
            break
        if stage == 1:
            cleaned = [clean_sequence(raw) for raw in chunk]
            comm.send(cleaned, dest=rank + 1, tag=WORK)
        elif stage == 2:
            vectors = [fingerprint(sequence, motifs) for sequence in chunk]
            comm.send(vectors, dest=rank + 1, tag=WORK)
        else:
            for counts in chunk:
                add_fingerprint(counts, tmf, sp)

    # STOP travels along the same path as the data, after the last chunk.
    if stage == 3:
        comm.send((tmf, sp), dest=0, tag=RESULT)
    else:
        comm.send(None, dest=rank + 1, tag=STOP)


def main():
    parser = argparse.ArgumentParser(description="Count DNA motif matches with MPI.")
    parser.add_argument("--seq", required=True)
    parser.add_argument("--motifs", required=True)
    parser.add_argument("--pattern", required=True, type=int, choices=[1, 2, 3])
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    error = None
    if args.pattern == 1 and size < 3:
        error = "Pattern 1 needs at least 3 processes."
    elif args.pattern == 2 and size != 4:
        error = "Pattern 2 needs exactly 4 processes."
    elif args.pattern == 3 and (size < 7 or (size - 1) % 3 != 0):
        error = "Pattern 3 needs 1 + 3i processes for at least 2 pipelines."
    if error:
        if rank == 0:
            print(error, file=sys.stderr)
        return 1

    # Only the manager reads files. If reading fails, let waiting workers exit.
    if rank == 0:
        try:
            sequences, motifs = read_inputs(args.seq, args.motifs)
        except (OSError, ValueError) as exc:
            print(exc, file=sys.stderr)
            motifs = None
        for worker in range(1, size):
            comm.send(motifs, dest=worker, tag=SETUP)
    else:
        motifs = comm.recv(source=0, tag=SETUP)
    if motifs is None:
        return 1

    if rank == 0:
        if args.pattern == 1:
            tmf, sp = task_pool_manager(comm, sequences, len(motifs))
        else:
            tmf, sp = pipeline_manager(comm, sequences, len(motifs))

        print("Total Motif Frequency (TMF)")
        for motif, count in zip(motifs, tmf):
            print(f"{motif}: {count}")
        print("\nSequence Prevalence (SP)")
        for motif, count in zip(motifs, sp):
            print(f"{motif}: {count}")
    elif args.pattern == 1:
        task_pool_worker(comm, motifs)
    else:
        pipeline_worker(comm, rank, motifs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
