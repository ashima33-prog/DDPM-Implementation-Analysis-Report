# complete_download.py
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

def download_cifar10():
    """Download CIFAR-10 dataset"""
    print(" Downloading CIFAR-10...")
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # This automatically downloads from the official source
    dataset = torchvision.datasets.CIFAR10(
        root='./cifar10_data',
        train=True,
        download=True,
        transform=transform
    )
    
    print(f" CIFAR-10 ready: {len(dataset)} samples")
    print(f"Classes: {dataset.classes}")
    return dataset

def download_mnist():
    """Download MNIST dataset"""
    print(" Downloading MNIST...")
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    # This automatically downloads from the official source
    dataset = torchvision.datasets.MNIST(
        root='./mnist_data',
        train=True,
        download=True,
        transform=transform
    )
    
    print(f" MNIST ready: {len(dataset)} samples")
    return dataset

if __name__ == "__main__":
    # Download both datasets
    cifar10 = download_cifar10()
    mnist = download_mnist()
    
    print("\n Both datasets downloaded successfully!")