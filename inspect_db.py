import chromadb

client = chromadb.Client(settings=chromadb.Settings(persist_directory="db"))
col = client.get_or_create_collection("pdf_data")

try:
    c = col.count()
    print("collection.count():", c)
except Exception as e:
    print("count() error:", e)
    try:
        data = col.get(include=['metadatas','documents','ids'])
        for k, v in data.items():
            if isinstance(v, list):
                print(f"{k}: {len(v)}")
        ids = data.get('ids', [])
        print('Sample ids:', ids[:10])
    except Exception as e2:
        print('get() error:', e2)
