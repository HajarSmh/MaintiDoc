from fastapi import HTTPException, UploadFile


def read_upload(file: UploadFile, max_mb: int) -> bytes:
    """Lit un fichier envoyé sans jamais charger plus que la limite autorisée."""
    limit = max_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"Image trop volumineuse (maximum {max_mb} Mo).")
    return data
