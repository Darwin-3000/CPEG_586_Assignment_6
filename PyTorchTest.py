import sys
import numpy as np
import  torch


def main():

    x = np.arange(100)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Pytroch will use: ", device)

    x_tensor = torch.from_numpy(x).float().to(device)
    print(type(x_tensor))

if __name__ == "__main__":
    sys.exit(int(main() or 0))
