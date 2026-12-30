# Additional dataset demos

The following profiles use [autonomy_datasets](https://github.com/thinking-cars/autonomy_datasets) to download and replay datasets with ground truth.

## DrivIng

Allow X server access as in the quick start, then run from the repository root.

```bash
cd demo
docker compose --profile driving up -d
docker compose --profile driving logs -f autonomy-datasets-driving
```

The initial [DrivIng](https://doi.org/10.7910/DVN/VBZKDY) download and conversion may take several hours. See the [dataset license](https://creativecommons.org/licenses/by-nc-nd/4.0/) and [detector parameters](config/point_cloud_object_detection.driving.params.yml). The [model](assets/models/README.md) was trained on a subset of DrivIng, so evaluate generalization on independent data.

Stop with `docker compose --profile driving down` and revoke X server access with `xhost -local:`.

## Example setup for the [NVIDIA PhysicalAI Autonomous Vehicles dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)

1. Create a read-only [Hugging Face access token](https://huggingface.co/settings/tokens/new?tokenType=read).
2. Accept the dataset terms on the [NVIDIA dataset page](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles).
3. Store the token in `demo/.env`.

   ```dotenv
   HF_TOKEN=your_token_here
   ```

4. Allow the containers to access the local X server and start the profile.

   ```bash
   xhost +local:
   cd demo
   docker compose --profile nvidia up -d
   ```

   ⚠️ The first scene may take at least several minutes to download and convert.

   ℹ️ Change the country with `nvidia_filter_countries` in [`config/autonomy_datasets.nvidia.params.yml`](config/autonomy_datasets.nvidia.params.yml). Generated data is stored under `demo/data/datasets` and can be reused in later runs.

5. Stop the demo and revoke X server access.

    ```bash
    docker compose --profile nvidia down
    xhost -local:
    ```
