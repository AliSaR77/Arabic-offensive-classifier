// Keep the interface in English while preserving RTL direction inside Arabic
// text-entry fields through CSS.
try {
  Object.defineProperty(navigator, "language", {get: () => "en", configurable: true});
  Object.defineProperty(navigator, "languages", {get: () => ["en"], configurable: true});
} catch (_) {}
document.documentElement.lang = "en";
document.documentElement.dir = "ltr";
