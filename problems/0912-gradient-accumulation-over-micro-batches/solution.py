import torch

def accumulated_step(model, micro_batches, optimizer, criterion) -> float:
    optimizer.zero_grad()

    count_batches = len(micro_batches)
    losses = []
    for x, y in micro_batches:
        outputs = model(x)
        loss = criterion(outputs, y) / count_batches
        losses.append(loss.item())
        loss.backward()
    optimizer.step()
    return sum(losses) / len(losses) * count_batches
