import sys
import torch
import math
import Utils

def main():
    # Create Tensors to hold input and outputs.
    x = torch.linspace(-math.pi, math.pi, 2000)
    y = torch.sin(x)
    xx = x.reshape(len(x), 1)

    # Use the nn package to define our model as a sequence of layers.
    # nn.Sequential is a Module which contains other Modules, and applies them in sequence to produce its output.
    # The Linear Module computes output from input using a linear function, and holds internal Tensors for its weight and bias.
    # The Flatten layer flattens the output of the linear layer to a 1D tensor, to match the shape of y.
    model = torch.nn.Sequential(
        torch.nn.Linear(1, 5),
        torch.nn.Tanh(),
        #torch.nn.RelU(),
        #torch.nn.Sigmoid(),

        torch.nn.Linear(5, 1),
        torch.nn.Tanh(),
        #torch.nn.RelU,
        #torch.nn.Sigmoid,
        torch.nn.Flatten(0, 1)
    )

    # Mean Squared Error (MSE) loss function
    loss_fn = torch.nn.MSELoss(reduction='sum')
    learning_rate = 0.0001  # 1e-6

    for t in range(20000):
        # Forward pass: compute predicted y by passing x to the model
        y_pred = model(xx)

        # Compute and print loss
        loss = loss_fn(y_pred, y)
        if t % 100 == 99:
            print(t, loss.item())

        # Zero the gradients before running the backward pass
        model.zero_grad()

        # Backward: compute gradient of the loss w.r.t all learnable parameters
        loss.backward()

        # Update weights using gradient descent
        with torch.no_grad():
            for param in model.parameters():
                param -= learning_rate * param.grad

    # Access the first layer of model as model[0]
    linear_layer = model[0]

    # Detach tensors and convert to numpy for visualization
    y_pred = model(xx)
    y_pred = y_pred.detach().numpy()
    y = y.detach().numpy()
    Utils.plot_predicted_vs_actual(y_pred, y)

if __name__ == "__main__":
    sys.exit(int(main() or 0))