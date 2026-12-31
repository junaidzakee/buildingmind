/** The sign-in client reads the browser's address when it is loaded; unit tests run without a browser. */
const memory = { getItem: () => null, setItem: () => undefined, removeItem: () => undefined, key: () => null, length: 0, clear: () => undefined }
Object.assign(globalThis, { window: { location: { origin: 'http://localhost:5173' }, sessionStorage: memory, localStorage: memory, addEventListener: () => undefined, dispatchEvent: () => true } })
