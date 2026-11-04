import torch


class KMeansClustering:
    """
    K-Means clustering with K-Means++ initialization.

    Groups numerical representations without requiring labels.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        max_iterations: int = 100,
        tolerance: float = 1e-4,
        random_state: int | None = None,
    ):
        if not isinstance(n_clusters, int) or isinstance(n_clusters, bool):
            raise TypeError("n_clusters must be an integer.")

        if n_clusters < 1:
            raise ValueError("n_clusters must be at least 1.")

        if not isinstance(max_iterations, int) or isinstance(max_iterations, bool):
            raise TypeError("max_iterations must be an integer.")

        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")

        if tolerance < 0:
            raise ValueError("tolerance cannot be negative.")

        self.n_clusters = n_clusters
        self.max_iterations = max_iterations
        self.tolerance = float(tolerance)
        self.random_state = random_state

        self.cluster_centers_: torch.Tensor | None = None
        self.labels_: torch.Tensor | None = None
        self.inertia_: float | None = None
        self.n_iterations_: int = 0

    def _validate_data(self, data: torch.Tensor) -> torch.Tensor:
        if not isinstance(data, torch.Tensor):
            raise TypeError("data must be a PyTorch tensor.")

        if data.ndim != 2:
            raise ValueError("data must have shape [samples, features].")

        if data.shape[0] == 0 or data.shape[1] == 0:
            raise ValueError("data cannot have empty dimensions.")

        if data.shape[0] < self.n_clusters:
            raise ValueError(
                "Number of samples must be at least n_clusters."
            )

        if not data.is_floating_point():
            raise TypeError("data must use a floating-point dtype.")

        if not torch.isfinite(data).all():
            raise ValueError("data must contain only finite values.")

        return data

    def _initialize_centers(
        self,
        data: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Initialize centers using the K-Means++ algorithm."""

        sample_count = data.shape[0]
        device = data.device

        first_index = torch.randint(
            sample_count,
            (1,),
            generator=generator,
            device=device,
        )

        centers = [data[first_index.item()]]

        for _ in range(1, self.n_clusters):
            distances = torch.cdist(
                data,
                torch.stack(centers),
            ).square().amin(dim=1)

            probabilities = distances / distances.sum()

            if not torch.isfinite(probabilities).all() or probabilities.sum() <= 0:
                chosen = torch.randint(
                    sample_count,
                    (1,),
                    generator=generator,
                    device=device,
                ).item()
            else:
                chosen = torch.multinomial(
                    probabilities,
                    num_samples=1,
                    generator=generator,
                ).item()

            centers.append(data[chosen])

        return torch.stack(centers)

    def fit(self, data: torch.Tensor) -> "KMeansClustering":
        """Discover clusters in the supplied data."""

        data = self._validate_data(data)

        generator = torch.Generator(device=data.device)

        if self.random_state is not None:
            generator.manual_seed(self.random_state)

        centers = self._initialize_centers(data, generator)

        for iteration in range(self.max_iterations):
            distances = torch.cdist(data, centers)
            labels = distances.argmin(dim=1)

            new_centers = centers.clone()

            for cluster_index in range(self.n_clusters):
                members = data[labels == cluster_index]

                if members.shape[0] > 0:
                    new_centers[cluster_index] = members.mean(dim=0)
                else:
                    # Reinitialize an empty cluster using a distant sample.
                    nearest_distances = distances.amin(dim=1)
                    farthest_index = nearest_distances.argmax()
                    new_centers[cluster_index] = data[farthest_index]

            shift = torch.linalg.vector_norm(new_centers - centers)
            centers = new_centers

            self.n_iterations_ = iteration + 1

            if shift.item() <= self.tolerance:
                break

        final_distances = torch.cdist(data, centers)
        labels = final_distances.argmin(dim=1)

        inertia = final_distances[
            torch.arange(data.shape[0], device=data.device),
            labels,
        ].square().sum()

        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = float(inertia.item())

        return self

    def predict(self, data: torch.Tensor) -> torch.Tensor:
        """Assign new samples to their nearest cluster center."""

        if self.cluster_centers_ is None:
            raise RuntimeError("Fit the clustering model before prediction.")

        if not isinstance(data, torch.Tensor):
            raise TypeError("data must be a PyTorch tensor.")

        if data.ndim != 2:
            raise ValueError("data must have shape [samples, features].")

        if data.shape[0] == 0 or data.shape[1] != self.cluster_centers_.shape[1]:
            raise ValueError("data has an invalid shape.")

        if not data.is_floating_point():
            raise TypeError("data must use a floating-point dtype.")

        if data.device != self.cluster_centers_.device:
            raise ValueError("data and cluster centers must use the same device.")

        if not torch.isfinite(data).all():
            raise ValueError("data must contain only finite values.")

        distances = torch.cdist(data, self.cluster_centers_)

        return distances.argmin(dim=1)

    def fit_predict(self, data: torch.Tensor) -> torch.Tensor:
        """Fit the model and return cluster assignments."""

        self.fit(data)
        return self.labels_
