import torch 

a = torch.tensor([2, 3, 4])
b = torch.tensor([5, 6, 7])

print(torch.dot(a, b)) 
print((a * b).sum())