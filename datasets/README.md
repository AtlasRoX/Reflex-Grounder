# datasets/

Downloaded and converted data goes here. Git ignores everything in this folder except this file.

To fetch AndroidControl (Google Research, Apache 2.0), run:

```bash
python -m reflex_grounder.data.androidcontrol --out datasets/androidcontrol --shards 0-19
```

- It streams the 20 shards (about 50 GB) from the public bucket and keeps only the element tables, about 80 MB.
- Four processes over shards 0-4, 5-9, 10-14 and 15-19 took about 75 minutes on a home connection.
- A shard that is already converted is skipped. A dropped connection restarts only the current shard.
