"""Cache the image assets for the pinned OpenThaiEval dataset as PNG files."""

from importlib import import_module
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from PIL import Image


if __name__ == '__main__':
    adapter = import_module('evalscope.benchmarks.openthaieval.openthaieval_adapter')
    dataset = Path(__file__).resolve().parents[1] / '.local/datasets/openthaieval'
    image_dir = dataset / 'images'
    image_dir.mkdir(exist_ok=True)
    frame = pd.read_parquet(dataset / 'data/test.parquet')
    urls = {}
    for row in frame.loc[frame['requires_image']].itertuples():
        prompt = row.instruction + '\n' + row.input
        images = adapter.IMAGE_PATTERN.findall(prompt)
        if not images or len(images) != prompt.count('!['):
            raise ValueError(f'Unsupported image markup in {row.item_id}')
        urls.update({image_id: url for url, image_id in images})

    with requests.Session() as session:
        for image_id, url in urls.items():
            target = image_dir / f'{image_id}.png'
            if target.exists():
                continue
            response = session.get(url, timeout=20)
            response.raise_for_status()
            with Image.open(BytesIO(response.content)) as image:
                temp = target.with_suffix('.tmp')
                image.convert('RGB').save(temp, 'PNG')
                temp.replace(target)
    print(f'Cached {len(urls)} images for {int(frame["requires_image"].sum())} questions.')
