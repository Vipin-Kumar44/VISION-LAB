import { openDB } from 'idb'

/** One IndexedDB for everything saved in the browser. Version 2 adds pipelines; existing experiments are untouched. */
export const dbp = () => openDB('visionlab', 2, {
  upgrade(db) {
    if (!db.objectStoreNames.contains('experiments')) db.createObjectStore('experiments', { keyPath: 'id' })
    if (!db.objectStoreNames.contains('pipelines')) db.createObjectStore('pipelines', { keyPath: 'id' })
  },
})
