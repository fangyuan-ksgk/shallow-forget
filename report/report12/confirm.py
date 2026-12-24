"""Additional disjoint draws for the selected source direction."""

import train as task

if __name__ == "__main__":
    task.torch.cuda.set_per_process_memory_fraction(0.17)
    task.names = ["samsum", "pubmed"]
    m = task.tr.model(160)
    original = task.state(m)
    for r in range(209, 217):
        task.run(m, original, r, "samsum")
