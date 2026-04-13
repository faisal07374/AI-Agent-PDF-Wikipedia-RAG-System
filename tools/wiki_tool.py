import urllib.request
import urllib.parse
import json


def wiki_lookup(term):
    """Return a dict with 'summary' and 'url' for the given term, or None if not found."""
    if not term:
        return None

    title = urllib.parse.quote(term.replace(' ', '_'))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "tools-wiki/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                return None
            data = json.load(resp)
            extract = data.get('extract')
            if extract:
                return {"summary": extract.strip(), "url": f"https://en.wikipedia.org/wiki/{title}"}
    except Exception:
        return None

    return None
