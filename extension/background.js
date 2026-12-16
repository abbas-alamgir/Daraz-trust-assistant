// Service worker (Manifest V3). All logic lives in src/background_core.js so it can be unit-tested.
importScripts("src/background_core.js");
self.DarazTrust.register(chrome);
