import flwr as fl
import tensorflow as tf
import os
from train import build_model, load_local_hospital_data

# 1. Load local hospital data
print("Loading local hospital data...")
(x_train, y_train), (x_test, y_test) = load_local_hospital_data()

# 2. Build and Compile the model
model = build_model() 

# 3. Define the Flower Client
class HospitalClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        return model.get_weights()

    def fit(self, parameters, config):
        model.set_weights(parameters)
        print("Training round started...")
        model.fit(x_train, y_train, epochs=1, batch_size=32, verbose=1)
        return model.get_weights(), len(x_train), {}

    def evaluate(self, parameters, config):
        model.set_weights(parameters)
        loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
        print(f"Evaluation finished. Accuracy: {accuracy:.4f}")
        return loss, len(x_test), {"accuracy": accuracy}

# 4. Start the client (using localhost for your PC)
if __name__ == "__main__":
    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080", 
        client=HospitalClient()
    )