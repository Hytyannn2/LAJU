// Ask the engine (next.config rewrites /engine/* to port 8000); its error text becomes the message shown.
export async function call<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const detail = body?.detail;
    throw new Error(
      detail
        ? typeof detail === "string"
          ? detail[0].toUpperCase() + detail.slice(1)
          : JSON.stringify(detail)
        : `Engine returned ${res.status}. Is it running on port 8000? (see README)`,
    );
  }
  return res.json();
}
