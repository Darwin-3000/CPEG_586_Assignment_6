import sys
import torch
import math
import Utils

def main():
    # Create Tensors to hold input and outputs
    x = torch.linspace(-math.pi, math.pi, 2000)
    y = torch.sin(x)

    # For this example, the output y is a linear function of (x, x^2, x^3)
    # Prepare the tensor (x, x^2, x^3)
    p = torch.tensor([1, 2, 3])
    xx = x.unsqueeze(-1).pow(p)  # shape: (2000, 3)

    # Define the model using nn.Sequential
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 1),
        torch.nn.Flatten(0, 1)  # Flatten to 1D to match shape of y
    )

    # Define the loss function (Mean Squared Error)
    loss_fn = torch.nn.MSELoss(reduction='sum')
    learning_rate = 1e-6

    for t in range(2000):
        # Forward pass: compute predicted y
        y_pred = model(xx)

        # Compute and print loss
        loss = loss_fn(y_pred, y)
        if t % 100 == 99:
            print(t, loss.item())

        # Zero gradients before backward pass
        model.zero_grad()

        # Backward pass: compute gradient of the loss with respect to all learnable parameters
        loss.backward()

        # Update the weights using gradient descent
        with torch.no_grad():
            for param in model.parameters():
                param -= learning_rate * param.grad

    # Access the first linear layer to inspect weights and bias
    linear_layer = model[0]
    print(f'Result: y = {linear_layer.bias.item()} '
          f'+ {linear_layer.weight[:,0].item()} x '
          f'+ {linear_layer.weight[:,1].item()} x^2 '
          f'+ {linear_layer.weight[:,2].item()} x^3')

    # Visualize predictions
    y_pred = model(xx).detach().numpy()
    y = y.detach().numpy()
    Utils.plot_predicted_vs_actual(y_pred, y)

if __name__ == "__main__":
    sys.exit(int(main() or 0))