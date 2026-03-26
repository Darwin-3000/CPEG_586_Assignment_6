import sys
import torch
import math
import Utils

def main():
    dtype = torch.float
    device = torch.device("cpu")
    # device = torch.device("cuda:0") # Uncomment this to run on GPU

    # Create Tensors to hold input and outputs
    # By default, requires_grad=False, which indicates we do not need to
    # compute gradients with respect to these Tensors during the backward pass
    x = torch.linspace(-math.pi, math.pi, 2000, device=device, dtype=dtype)
    y = torch.sin(x)

    # Create random Tensors for weights
    # For a third order polynomial, we need 4 weights: y = ax^3 + bx^2 + cx + d
    # Setting requires_grad=True indicates that we want gradients computed automatically
    a = torch.randn((), device=device, dtype=dtype, requires_grad=True)
    b = torch.randn((), device=device, dtype=dtype, requires_grad=True)
    c = torch.randn((), device=device, dtype=dtype, requires_grad=True)
    d = torch.randn((), device=device, dtype=dtype, requires_grad=True)

    learning_rate = 1e-6

    for t in range(2000):
        # Forward pass: compute predicted y using operations on Tensors
        y_pred = a * x**3 + b * x**2 + c * x + d

        # Compute and print loss using operations on Tensors
        # loss.item() gets the scalar value held in the loss
        loss = (y_pred - y).pow(2).sum()
        if t % 100 == 99:
            print(t, loss.item())

        # Use autograd to compute the backward pass
        loss.backward()

        # Manually update weights using gradient descent
        # Wrap in torch.no_grad() to prevent tracking this in autograd
        with torch.no_grad():
            a -= learning_rate * a.grad
            b -= learning_rate * b.grad
            c -= learning_rate * c.grad
            d -= learning_rate * d.grad

            # Manually zero the gradients after updating weights
            a.grad = None
            b.grad = None
            c.grad = None
            d.grad = None

    print(f'Result: y = {a.item()} x^3 + {b.item()} x^2 + {c.item()} x + {d.item()}')

    # Convert tensors to numpy for plotting
    y_pred = y_pred.detach().numpy()
    y = y.detach().numpy()

    # Visualize the results
    Utils.plot_predicted_vs_actual(y_pred, y)

if __name__ == "__main__":
    sys.exit(int(main() or 0))