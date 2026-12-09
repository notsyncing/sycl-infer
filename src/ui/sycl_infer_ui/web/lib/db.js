// Minimal IndexedDB wrapper: one promise per transaction, no library.

const DB_NAME = "sycl-infer-ui";
const DB_VERSION = 1;
let dbPromise = null;

function open() {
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

async function run(store, mode, fn) {
    const db = await open();
    return new Promise((resolve, reject) => {
        const t = db.transaction(store, mode);
        const s = t.objectStore(store);
        let req;
        try { req = fn(s); } catch (e) { reject(e); return; }
        let result;
        if (req) req.onsuccess = () => { result = req.result; };
        t.oncomplete = () => resolve(result);
        t.onerror = () => reject(t.error);
        t.onabort = () => reject(t.error || new Error("transaction aborted"));
    });
}

export const put = (store, value) => run(store, "readwrite", (s) => s.put(value));
export const get = (store, key) => run(store, "readonly", (s) => s.get(key));
export const getAll = (store) => run(store, "readonly", (s) => s.getAll());
export const del = (store, key) => run(store, "readwrite", (s) => s.delete(key));
export const clear = (store) => run(store, "readwrite", (s) => s.clear());
export const getAllByIndex = (store, index, key) =>
    run(store, "readonly", (s) => s.index(index).getAll(key));
