import torch
from torchvision import datasets, transforms
from model import SimpleCNN


def load_model(path, device):
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def predict(model, image_tensor, device):
    image_tensor = image_tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, dim=1)
    return pred.item(), conf.item()


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST(root='./data', train=False, download=False, transform=transform)

    model = load_model('mnist_cnn.pth', device)

    img, label = test_dataset[0]
    pred, conf = predict(model, img, device)
    print(f"True: {label}, Predicted: {pred}, Confidence: {conf:.4f}")