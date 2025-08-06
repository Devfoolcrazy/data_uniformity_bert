from src import DataLoader, Embedder, UniformityAnalyzer, Visualizer

# Chargement direct avec vos paramètres actuels
dataset = DataLoader.load_csv(
    "/Users/lefebvreremy/POC/data_uniformity_visualisation/_data/input/intent_root_V_1_5.csv",
    separator=";",
    text_column="text",
    label_column="label",
)

# Création de l'embedder CamemBERTav2 avec cache
embedder = Embedder.create_camembertav2_embedder(batch_size=16, use_cache=True)
embeddings = embedder.embed_dataset(dataset)

analyzer = UniformityAnalyzer()
metrics = analyzer.analyze(embeddings, dataset.labels)


# Génération de toutes les visualisations
visualizer = Visualizer()
saved_files = visualizer.create_all_visualizations(
    embeddings, dataset.labels, metrics, dataset.texts, "output/viz"
)

outlier_texts = [dataset.texts[i] for i in metrics.outlier_indices]
print(outlier_texts)
