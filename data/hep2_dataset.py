import random
import pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split

from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from preprocessing import get_preprocessing_transform


class RandomRotate90:
    """
    Rotaciona a imagem PIL em múltiplos exatos de 90 graus (0, 90, 180 ou 270).
    Em imagens quadradas de células HEp-2 (78x78), preserva 100% dos pixels
    sem criar bordas pretas artificiais nem distorção por interpolação.
    """

    def __call__(self, img):
        angle = random.choice((0, 90, 180, 270))
        return img if angle == 0 else img.rotate(angle)


class Hep2Dataset(Dataset):

    def __init__(self, csv_file, image_dir, transform=None):

        self.data = pd.read_csv(
            csv_file,
            header=None,
            names=["filename", "label"]
        )

        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        row = self.data.iloc[idx]

        image_name = str(row["filename"])
        label = int(row["label"])

        image_path = self.image_dir / image_name

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


def get_original_transform(preprocessing="none", normalize=False):
    """Transformação determinística usada na avaliação/teste."""
    ops = []
    if preprocessing != "none":
        ops.append(get_preprocessing_transform(preprocessing))

    ops.extend([
        transforms.Resize(
            (224, 224),
            interpolation=transforms.InterpolationMode.BICUBIC,
            antialias=True
        ),
        transforms.ToTensor()
    ])

    if normalize:
        ops.append(
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        )

    return transforms.Compose(ops)


def get_train_transform(preprocessing="none", normalize=False, augment=True):
    """
    Transformação de treinamento com Data Augmentation espacial para células HEp-2
    (invariância a orientação microscópica: rotações 90° e espelhamentos H/V),
    seguindo a metodologia de Rodrigues et al. (2020) [11] citada no artigo.
    """
    ops = []
    if preprocessing != "none":
        ops.append(get_preprocessing_transform(preprocessing))

    if augment:
        ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            RandomRotate90()
        ])

    ops.extend([
        transforms.Resize(
            (224, 224),
            interpolation=transforms.InterpolationMode.BICUBIC,
            antialias=True
        ),
        transforms.ToTensor()
    ])

    if normalize:
        ops.append(
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        )

    return transforms.Compose(ops)


def _get_eligible_train_indices(train_dataset, test_dataset, exclude_test_duplicates=True):
    """Retorna índices de treino, removendo duplicatas do teste quando solicitado."""
    if not exclude_test_duplicates:
        return list(range(len(train_dataset)))

    test_filenames = set(test_dataset.data["filename"])
    eligible_indices = [
        index
        for index, filename in enumerate(train_dataset.data["filename"])
        if filename not in test_filenames
    ]
    overlap_count = len(train_dataset) - len(eligible_indices)
    if overlap_count:
        print(f"Removendo {overlap_count} imagem(ns) duplicada(s) do treino que também estão no teste.")
    return eligible_indices


def create_dataloaders(
    batch_size=32,
    preprocessing="none",
    normalize=False,
    augment=True,
    num_workers=0,
    pin_memory=False,
    validation_fraction=0.0,
    seed=42,
    val_split=None,
    exclude_test_duplicates=False,
):
    if val_split is not None:
        if validation_fraction not in (0.0, val_split):
            raise ValueError("Use apenas um valor entre val_split e validation_fraction")
        validation_fraction = val_split

    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("A fração de validação deve estar entre 0 (inclusive) e 1 (exclusive)")

    train_transform = get_train_transform(
        preprocessing=preprocessing,
        normalize=normalize,
        augment=augment
    )
    test_transform = get_original_transform(
        preprocessing=preprocessing,
        normalize=normalize
    )

    train_dataset = Hep2Dataset(
        csv_file="dataset/train.csv",
        image_dir="dataset/train",
        transform=train_transform
    )

    test_dataset = Hep2Dataset(
        csv_file="dataset/test.csv",
        image_dir="dataset/test",
        transform=test_transform
    )

    eligible_indices = _get_eligible_train_indices(
        train_dataset,
        test_dataset,
        exclude_test_duplicates=exclude_test_duplicates,
    )

    if validation_fraction:
        labels = train_dataset.data.iloc[eligible_indices]["label"].tolist()
        train_idx, val_idx = train_test_split(
            eligible_indices,
            test_size=validation_fraction,
            random_state=seed,
            stratify=labels
        )
        validation_dataset = Hep2Dataset(
            csv_file="dataset/train.csv",
            image_dir="dataset/train",
            transform=test_transform
        )
        train_dataset = Subset(train_dataset, train_idx)
        validation_dataset = Subset(validation_dataset, val_idx)
    elif len(eligible_indices) != len(train_dataset):
        train_dataset = Subset(train_dataset, eligible_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    if validation_fraction:
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    if validation_fraction:
        return train_loader, validation_loader, test_loader
    return train_loader, test_loader


def create_kfold_dataloaders(
    n_splits=5,
    batch_size=32,
    preprocessing="none",
    normalize=False,
    augment=True,
    num_workers=0,
    pin_memory=False,
    seed=42,
):
    """Cria folds estratificados apenas do CSV de treino e mantém o teste isolado."""
    if n_splits < 2:
        raise ValueError("n_splits precisa ser pelo menos 2")

    train_dataset = Hep2Dataset(
        csv_file="dataset/train.csv",
        image_dir="dataset/train",
        transform=get_train_transform(
            preprocessing=preprocessing,
            normalize=normalize,
            augment=augment,
        ),
    )
    validation_dataset = Hep2Dataset(
        csv_file="dataset/train.csv",
        image_dir="dataset/train",
        transform=get_original_transform(
            preprocessing=preprocessing,
            normalize=normalize,
        ),
    )
    test_dataset = Hep2Dataset(
        csv_file="dataset/test.csv",
        image_dir="dataset/test",
        transform=get_original_transform(
            preprocessing=preprocessing,
            normalize=normalize,
        ),
    )

    eligible_indices = _get_eligible_train_indices(
        train_dataset,
        test_dataset,
        exclude_test_duplicates=True,
    )

    labels = train_dataset.data.iloc[eligible_indices]["label"].to_numpy()
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for train_positions, validation_positions in splitter.split(eligible_indices, labels):
        fold_train_indices = [eligible_indices[i] for i in train_positions]
        fold_validation_indices = [eligible_indices[i] for i in validation_positions]
        fold_train = DataLoader(
            Subset(train_dataset, fold_train_indices),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        fold_validation = DataLoader(
            Subset(validation_dataset, fold_validation_indices),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        folds.append((fold_train, fold_validation))

    full_train_loader = DataLoader(
        Subset(train_dataset, eligible_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return folds, full_train_loader, test_loader
