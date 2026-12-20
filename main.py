from src.train import train_model


def main():

    print("\n" + "=" * 60)
    print("HOUSE PRICE PREDICTION")
    print("MACHINE LEARNING TRAINING PIPELINE")
    print("=" * 60)

    model, metrics = train_model()

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nFinal model evaluation:")

    for name, value in metrics.items():
        print(f"{name}: {value:,.4f}")


if __name__ == "__main__":
    main()