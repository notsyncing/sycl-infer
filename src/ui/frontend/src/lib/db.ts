// Minimal IndexedDB wrapper: one promise per transaction, no library.
// The schema is unchanged from the pre-Svelte UI, so existing browser
// conversations keep working after the rewrite.

const DB_NAME = "sycl-infer-ui";
const DB_VERSION = 1;
let dbPromise: Promise<IDBDatabase> | null = null;

function open(): Promise<IDBDatabase> {
    if (dbPromise) return dbPromise;
    dbPromise = new Promise((resolve, reject) => {
        const req = indexedDB.open(DB_NAME, DB_VERSION);
        req.onupgradeneeded = () => {
            const db = req.result;
            if (!db.objectStoreNames.contains("conversations")) {
                const s = db.createObjectStore("conversations", { keyPath: "id" });
                s.createIndex("updatedAt", "updatedAt");
            }
            if (!db.objectStoreNames.contains("messages")) {
                const s = db.createObjectStore("messages", { keyPath: "id" });
                s.createIndex("conversationId", "conversationId");
            }
            if (!db.objectStoreNames.contains("kv")) {
                db.createObjectStore("kv", { keyPath: "key" });
            }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
    });
    return dbPromise;
}

async function run<T>(store: string, mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest | void): Promise<T> {
    const db = await open();
    return new Promise((resolve, reject) => {
        const t = db.transaction(store, mode);
        const s = t.objectStore(store);
        let req: IDBRequest | void;
        try {
            req = fn(s);
        } catch (e) {
            reject(e);
            return;
        }
        let result: unknown;
        if (req) req.onsuccess = () => { result = req.result; };
        t.oncomplete = () => resolve(result as T);
        t.onerror = () => reject(t.error);
        t.onabort = () => reject(t.error || new Error("transaction aborted"));
    });
}

export const put = <T>(store: string, value: T) => run<void>(store, "readwrite", (s) => s.put(value as any));
export const get = <T>(store: string, key: string) => run<T | undefined>(store, "readonly", (s) => s.get(key));
export const getAll = <T>(store: string) => run<T[]>(store, "readonly", (s) => s.getAll());
export const del = (store: string, key: string) => run<void>(store, "readwrite", (s) => s.delete(key));
export const clear = (store: string) => run<void>(store, "readwrite", (s) => s.clear());
export const getAllByIndex = <T>(store: string, index: string, key: string) =>
    run<T[]>(store, "readonly", (s) => s.index(index).getAll(key));
