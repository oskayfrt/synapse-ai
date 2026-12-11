import type {Result} from './ResearchArchive';
export type SavedAnalysis = {id: string; date: string; image: {file: File; width: number; height: number}; result: Result};
const databaseName = 'synapse-local-analyses', storeName = 'analyses';
function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(databaseName, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(storeName, {keyPath: 'id'});
    request.onerror = () => reject(request.error);
    request.onblocked = () => reject(new Error('Geçmiş veritabanı başka bir sekmede açık.'));
    request.onsuccess = () => {request.result.onversionchange = () => request.result.close(); resolve(request.result);};
  });
}
async function transaction<T>(mode: IDBTransactionMode, action: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const database = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = database.transaction(storeName, mode);
    let request: IDBRequest<T>;
    try {request = action(tx.objectStore(storeName));} catch (error) {database.close(); reject(error); return;}
    tx.oncomplete = () => {database.close(); resolve(request.result);};
    tx.onerror = tx.onabort = () => {database.close(); reject(tx.error ?? new Error('Geçmiş işlemi tamamlanamadı.'));};
  });
}
export async function loadAnalyses(): Promise<SavedAnalysis[]> {
  const records = await transaction<SavedAnalysis[]>('readonly', store => store.getAll());
  return records.sort((a, b) => b.date.localeCompare(a.date));
}
export async function saveAnalysis(record: SavedAnalysis): Promise<void> {await transaction('readwrite', store => store.put(record));}
export async function deleteAnalysis(id: string): Promise<void> {await transaction('readwrite', store => store.delete(id));}
