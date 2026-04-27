import flwr as fl
import os

# Define the aggregation strategy
strategy = fl.server.strategy.FedAvg(
    min_fit_clients=2,       
    min_available_clients=2, 
)

# Start the server
if __name__ == "__main__":
    print("Server starting on port 8080...")
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=3),
        strategy=strategy,
    )

print("Federated Learning complete. The Global Model is ready for the Streamlit UI!")