/**
 * Google Drive Cloud Storage + Folder Organizer for FlashNotes Studio.
 * All notebooks (.flashnotes.json, multi-page SVG documents) and subfolders
 * live inside a managed "FlashNotes" folder on the user's Google Drive.
 * A lightweight IndexedDB draft buffer only protects unsaved edits before sign-in.
 */

import {
  APP_ROOT_FOLDER_NAME,
  DEFAULT_GOOGLE_CLIENT_ID,
  GOOGLE_DRIVE_SCOPES,
  NOTEBOOK_EXTENSION,
  STORAGE_KEYS,
} from "./config.js";

const DRIVE_API = "https://www.googleapis.com/drive/v3";
const DRIVE_UPLOAD_API = "https://www.googleapis.com/upload/drive/v3";
const DRAFT_DB_NAME = "flashnotes_cloud_draft_db";
const DRAFT_DB_VERSION = 2;
const DRAFT_STORE = "drafts";
const OFFLINE_NOTEBOOKS_STORE = "notebooks";
const OFFLINE_META_STORE = "meta";

function sanitizeFilename(name) {
  return String(name || "無題のノート")
    .trim()
    .replace(/[\\/:*?"<>|]/g, "_")
    .slice(0, 120) || "無題のノート";
}

function escapeQueryVal(val) {
  return String(val).replaceAll("\\", "\\\\").replaceAll("'", "\\'");
}

/* ---------------- IndexedDB Draft & Offline Notebook Library ---------------- */

function openDraftDb() {
  return new Promise((resolve, reject) => {
    if (!window.indexedDB) {
      resolve(null);
      return;
    }
    const req = indexedDB.open(DRAFT_DB_NAME, DRAFT_DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(DRAFT_STORE)) {
        db.createObjectStore(DRAFT_STORE);
      }
      if (!db.objectStoreNames.contains(OFFLINE_NOTEBOOKS_STORE)) {
        db.createObjectStore(OFFLINE_NOTEBOOKS_STORE, { keyPath: "localId" });
      }
      if (!db.objectStoreNames.contains(OFFLINE_META_STORE)) {
        db.createObjectStore(OFFLINE_META_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function saveActiveDraftBuffer(draftObj) {
  try {
    const db = await openDraftDb();
    if (!db) return;
    await new Promise((resolve, reject) => {
      const tx = db.transaction(DRAFT_STORE, "readwrite");
      tx.objectStore(DRAFT_STORE).put(draftObj, "active");
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    // Ignore quota/private-mode errors
  }
}

export async function loadActiveDraftBuffer() {
  try {
    const db = await openDraftDb();
    if (!db) return null;
    return await new Promise((resolve) => {
      const tx = db.transaction(DRAFT_STORE, "readonly");
      const req = tx.objectStore(DRAFT_STORE).get("active");
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => resolve(null);
    });
  } catch {
    return null;
  }
}

export async function saveOfflineNotebook({
  localId,
  driveFileId = null,
  title,
  folderId = "UNFILED",
  notebookData,
  updatedAt = new Date().toISOString(),
  dirtySync = false,
}) {
  try {
    const db = await openDraftDb();
    if (!db) return null;
    const id = localId || (driveFileId ? `drive:${driveFileId}` : `local:${Date.now().toString(36)}`);
    const cleanTitle = sanitizeFilename(title || notebookData?.title || "無題のノート");
    const pageCount = Array.isArray(notebookData?.pages) ? notebookData.pages.length : 1;
    const record = {
      localId: id,
      driveFileId: driveFileId || null,
      title: cleanTitle,
      folderId: folderId || "UNFILED",
      pageCount,
      updatedAt,
      dirtySync: Boolean(dirtySync),
      data: {
        ...notebookData,
        version: 2,
        title: cleanTitle,
        folderId: folderId || "UNFILED",
        updatedAt,
      },
    };
    await new Promise((resolve, reject) => {
      const tx = db.transaction(OFFLINE_NOTEBOOKS_STORE, "readwrite");
      tx.objectStore(OFFLINE_NOTEBOOKS_STORE).put(record);
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
    return record;
  } catch {
    return null;
  }
}

export async function listOfflineNotebooks() {
  try {
    const db = await openDraftDb();
    if (!db) return [];
    const items = await new Promise((resolve) => {
      const tx = db.transaction(OFFLINE_NOTEBOOKS_STORE, "readonly");
      const req = tx.objectStore(OFFLINE_NOTEBOOKS_STORE).getAll();
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => resolve([]);
    });
    return items
      .map((item) => ({
        localId: item.localId,
        driveFileId: item.driveFileId || null,
        title: item.title || item.data?.title || "無題のノート",
        folderId: item.folderId || "UNFILED",
        pageCount: item.pageCount || item.data?.pages?.length || 1,
        updatedAt: item.updatedAt || item.data?.updatedAt || "",
        dirtySync: Boolean(item.dirtySync),
      }))
      .sort((a, b) => String(b.updatedAt).localeCompare(String(a.updatedAt)));
  } catch {
    return [];
  }
}

export async function loadOfflineNotebook(localId) {
  try {
    const db = await openDraftDb();
    if (!db || !localId) return null;
    return await new Promise((resolve) => {
      const tx = db.transaction(OFFLINE_NOTEBOOKS_STORE, "readonly");
      const req = tx.objectStore(OFFLINE_NOTEBOOKS_STORE).get(localId);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => resolve(null);
    });
  } catch {
    return null;
  }
}

export async function deleteOfflineNotebook(localId) {
  try {
    const db = await openDraftDb();
    if (!db || !localId) return;
    await new Promise((resolve, reject) => {
      const tx = db.transaction(OFFLINE_NOTEBOOKS_STORE, "readwrite");
      tx.objectStore(OFFLINE_NOTEBOOKS_STORE).delete(localId);
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    // Ignore
  }
}

export async function saveOfflineFolders(folders) {
  try {
    const db = await openDraftDb();
    if (!db) return;
    await new Promise((resolve, reject) => {
      const tx = db.transaction(OFFLINE_META_STORE, "readwrite");
      tx.objectStore(OFFLINE_META_STORE).put(Array.isArray(folders) ? folders : [], "folders");
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    // Ignore
  }
}

export async function loadOfflineFolders() {
  try {
    const db = await openDraftDb();
    if (!db) return [];
    return await new Promise((resolve) => {
      const tx = db.transaction(OFFLINE_META_STORE, "readonly");
      const req = tx.objectStore(OFFLINE_META_STORE).get("folders");
      req.onsuccess = () => resolve(Array.isArray(req.result) ? req.result : []);
      req.onerror = () => resolve([]);
    });
  } catch {
    return [];
  }
}

/* ---------------- Google Drive Client ---------------- */

export class GoogleDriveStore {
  constructor({ onAuthChange } = {}) {
    this.onAuthChange = onAuthChange || (() => {});
    this.clientId = this._resolveInitialClientId();
    this.accessToken = null;
    this.tokenExpiresAt = 0;
    this.userEmail = this._loadSavedEmail();
    this.rootFolderId = null;
    this.tokenClient = null;
    this._refreshTimer = null;
    this._restoreSavedSession();
  }

  _loadSavedEmail() {
    try {
      return (localStorage.getItem(STORAGE_KEYS.userEmail) || "").trim();
    } catch {
      return "";
    }
  }

  _saveSession() {
    try {
      if (this.accessToken && this.tokenExpiresAt > Date.now() + 15000) {
        localStorage.setItem(
          STORAGE_KEYS.authSession,
          JSON.stringify({
            clientId: this.clientId,
            accessToken: this.accessToken,
            expiresAt: this.tokenExpiresAt,
            userEmail: this.userEmail || "",
            rootFolderId: this.rootFolderId || null,
          })
        );
      }
      if (this.userEmail) {
        localStorage.setItem(STORAGE_KEYS.userEmail, this.userEmail);
      }
      localStorage.removeItem("flashnotes_gdrive_signed_out");
    } catch {
      // Ignore storage access errors
    }
  }

  _clearSavedSession({ clearEmail = false } = {}) {
    try {
      localStorage.removeItem(STORAGE_KEYS.authSession);
      if (clearEmail) {
        localStorage.removeItem(STORAGE_KEYS.userEmail);
      }
    } catch {
      // Ignore storage access errors
    }
  }

  _restoreSavedSession() {
    try {
      if (localStorage.getItem("flashnotes_gdrive_signed_out") === "1") return;
      const raw = localStorage.getItem(STORAGE_KEYS.authSession);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (
        saved &&
        saved.clientId === this.clientId &&
        saved.accessToken &&
        Number(saved.expiresAt) > Date.now() + 30000
      ) {
        this.accessToken = saved.accessToken;
        this.tokenExpiresAt = Number(saved.expiresAt);
        if (saved.userEmail) this.userEmail = saved.userEmail;
        if (saved.rootFolderId) this.rootFolderId = saved.rootFolderId;
        this._scheduleSilentRefresh();
      } else {
        localStorage.removeItem(STORAGE_KEYS.authSession);
      }
    } catch {
      // Ignore corrupted storage
    }
  }

  _scheduleSilentRefresh() {
    clearTimeout(this._refreshTimer);
    if (!this.accessToken || !this.tokenExpiresAt) return;
    const msUntilRefresh = Math.max(15000, this.tokenExpiresAt - Date.now() - 180000);
    this._refreshTimer = setTimeout(() => {
      if (document.hidden) return;
      this.connect({ interactive: false, timeoutMs: 4500 }).catch(() => {});
    }, msUntilRefresh);
  }

  _resolveInitialClientId() {
    try {
      const url = new URL(window.location.href);
      const fromParam = url.searchParams.get("gdrive_client_id");
      if (fromParam && fromParam.trim()) {
        const cleaned = fromParam.trim();
        localStorage.setItem(STORAGE_KEYS.clientId, cleaned);
        url.searchParams.delete("gdrive_client_id");
        window.history.replaceState({}, "", url.toString());
        return cleaned;
      }
      const saved = localStorage.getItem(STORAGE_KEYS.clientId);
      if (saved && saved.trim()) return saved.trim();
    } catch {
      // Ignore storage access errors
    }
    return DEFAULT_GOOGLE_CLIENT_ID;
  }

  getClientId() {
    return this.clientId;
  }

  setClientId(nextId) {
    const cleaned = String(nextId || "").trim();
    this.clientId = cleaned;
    try {
      if (cleaned) localStorage.setItem(STORAGE_KEYS.clientId, cleaned);
      else localStorage.removeItem(STORAGE_KEYS.clientId);
    } catch {
      // Ignore storage access errors
    }
    this.tokenClient = null;
    this.signOut({ silent: true, userInitiated: false });
  }

  isConfigured() {
    return Boolean(this.clientId && this.clientId.includes(".apps.googleusercontent.com"));
  }

  isConnected() {
    return Boolean(this.accessToken && Date.now() < this.tokenExpiresAt - 15000);
  }

  getShareableConfigUrl() {
    const u = new URL(window.location.href);
    if (this.clientId) {
      u.searchParams.set("gdrive_client_id", this.clientId);
    }
    return u.toString();
  }

  async _waitForGis(timeoutMs = 6000) {
    if (typeof navigator !== "undefined" && !navigator.onLine) {
      throw new Error("現在オフラインのため Google Drive には接続できません。ノートは端末に保存されます。");
    }
    const start = Date.now();
    while (!window.google?.accounts?.oauth2) {
      if (Date.now() - start > timeoutMs) {
        throw new Error(
          "Googleログインライブラリ (accounts.google.com/gsi/client) の読み込みに失敗しました。オフラインか広告ブロッカーを確認してください。"
        );
      }
      await new Promise((r) => setTimeout(r, 120));
    }
  }

  async trySilentConnect() {
    if (!this.isConfigured()) return false;
    try {
      if (localStorage.getItem("flashnotes_gdrive_signed_out") === "1") return false;
    } catch {
      // Ignore
    }

    // If a valid cached token was restored from localStorage, verify it lightly and ensure root folder
    if (this.isConnected()) {
      try {
        if (!this.userEmail) {
          await this._fetchUserInfo();
        }
        await this.ensureRootFolder();
        this._saveSession();
        this.onAuthChange(this.getStatus());
        return true;
      } catch {
        // Cached token was revoked or invalid; clear and fall through to silent GIS refresh
        this.accessToken = null;
        this.tokenExpiresAt = 0;
        this._clearSavedSession({ clearEmail: false });
      }
    }

    try {
      await this.connect({ interactive: false, timeoutMs: 4500 });
      return true;
    } catch {
      return false;
    }
  }

  async connect({ interactive = true, forceSelectAccount = false, timeoutMs = 0 } = {}) {
    if (!this.isConfigured()) {
      const err = new Error("NEED_CLIENT_ID");
      err.code = "NEED_CLIENT_ID";
      throw err;
    }
    if (this.isConnected() && !forceSelectAccount) {
      return this.accessToken;
    }
    await this._waitForGis();

    const token = await new Promise((resolve, reject) => {
      let settled = false;
      let timer = null;
      const done = (fn, val) => {
        if (settled) return;
        settled = true;
        if (timer) clearTimeout(timer);
        fn(val);
      };

      if (timeoutMs > 0) {
        timer = setTimeout(() => {
          done(reject, new Error("Googleサイレント認証がタイムアウトしました。"));
        }, timeoutMs);
      }

      const clientOpts = {
        client_id: this.clientId,
        scope: GOOGLE_DRIVE_SCOPES,
        callback: (resp) => {
          if (resp.error) {
            done(reject, new Error(`Google認証エラー: ${resp.error_description || resp.error}`));
            return;
          }
          this.accessToken = resp.access_token;
          const ttlSec = Number(resp.expires_in || 3500);
          this.tokenExpiresAt = Date.now() + ttlSec * 1000;
          done(resolve, this.accessToken);
        },
        error_callback: (err) => {
          done(reject, new Error(err?.message || "Googleログインがキャンセルされました。"));
        },
      };
      if (this.userEmail && !forceSelectAccount) {
        clientOpts.hint = this.userEmail;
      }

      this.tokenClient = window.google.accounts.oauth2.initTokenClient(clientOpts);
      const reqOpts = {};
      if (!interactive) {
        reqOpts.prompt = "none";
      } else if (forceSelectAccount) {
        reqOpts.prompt = "select_account";
      } else {
        // Empty prompt skips the consent screen whenever the user has already granted access
        reqOpts.prompt = "";
      }
      if (this.userEmail && !forceSelectAccount) {
        reqOpts.hint = this.userEmail;
      }
      this.tokenClient.requestAccessToken(reqOpts);
    });

    await this._fetchUserInfo().catch(() => {});
    await this.ensureRootFolder();
    this._saveSession();
    this._scheduleSilentRefresh();
    this.onAuthChange(this.getStatus());
    return token;
  }

  signOut({ silent = false, userInitiated = true } = {}) {
    clearTimeout(this._refreshTimer);
    this._refreshTimer = null;
    const tok = this.accessToken;
    this.accessToken = null;
    this.tokenExpiresAt = 0;
    this.rootFolderId = null;
    if (userInitiated) {
      this.userEmail = "";
      this._clearSavedSession({ clearEmail: true });
      try {
        localStorage.setItem("flashnotes_gdrive_signed_out", "1");
      } catch {
        // Ignore
      }
    } else {
      this._clearSavedSession({ clearEmail: false });
    }
    if (tok && window.google?.accounts?.oauth2?.revoke) {
      try {
        window.google.accounts.oauth2.revoke(tok, () => {});
      } catch {
        // Ignore revoke error
      }
    }
    if (!silent) this.onAuthChange(this.getStatus());
  }

  getStatus() {
    return {
      configured: this.isConfigured(),
      connected: this.isConnected(),
      userEmail: this.userEmail,
      rootFolderId: this.rootFolderId,
    };
  }

  async _authFetch(url, options = {}, retryOn401 = true) {
    if (!this.isConnected()) {
      await this.connect({ interactive: false, timeoutMs: 4500 }).catch(async () => {
        await this.connect({ interactive: true });
      });
    }
    const headers = new Headers(options.headers || {});
    headers.set("Authorization", `Bearer ${this.accessToken}`);
    const res = await fetch(url, { ...options, headers });
    if (res.status === 401 && retryOn401) {
      this.accessToken = null;
      this.tokenExpiresAt = 0;
      this._clearSavedSession({ clearEmail: false });
      await this.connect({ interactive: false, timeoutMs: 4500 }).catch(async () => {
        await this.connect({ interactive: true });
      });
      return this._authFetch(url, options, false);
    }
    if (!res.ok) {
      const txt = await res.text().catch(() => "");
      throw new Error(`Google Drive API エラー (${res.status}): ${txt.slice(0, 180)}`);
    }
    return res;
  }

  async _fetchUserInfo() {
    const res = await this._authFetch("https://www.googleapis.com/oauth2/v3/userinfo");
    const data = await res.json();
    this.userEmail = data.email || "";
  }

  async ensureRootFolder() {
    if (this.rootFolderId) return this.rootFolderId;
    const q = [
      "mimeType = 'application/vnd.google-apps.folder'",
      "trashed = false",
      `name = '${escapeQueryVal(APP_ROOT_FOLDER_NAME)}'`,
      "appProperties has { key='app' and value='flashnotes' }",
    ].join(" and ");

    const listUrl = `${DRIVE_API}/files?q=${encodeURIComponent(q)}&fields=files(id,name)&pageSize=10`;
    const listRes = await this._authFetch(listUrl);
    const listData = await listRes.json();
    if (listData.files && listData.files.length > 0) {
      this.rootFolderId = listData.files[0].id;
      return this.rootFolderId;
    }

    // Fallback check by exact folder name in root if created manually earlier
    const qName = `mimeType = 'application/vnd.google-apps.folder' and trashed = false and name = '${escapeQueryVal(
      APP_ROOT_FOLDER_NAME
    )}' and 'root' in parents`;
    const fallbackRes = await this._authFetch(
      `${DRIVE_API}/files?q=${encodeURIComponent(qName)}&fields=files(id,name)&pageSize=5`
    );
    const fallbackData = await fallbackRes.json();
    if (fallbackData.files && fallbackData.files.length > 0) {
      this.rootFolderId = fallbackData.files[0].id;
      return this.rootFolderId;
    }

    const createRes = await this._authFetch(`${DRIVE_API}/files`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: APP_ROOT_FOLDER_NAME,
        mimeType: "application/vnd.google-apps.folder",
        appProperties: { app: "flashnotes", role: "root" },
      }),
    });
    const created = await createRes.json();
    this.rootFolderId = created.id;
    return this.rootFolderId;
  }

  /* ---------------- Folder CRUD ---------------- */

  async listFolders() {
    const rootId = await this.ensureRootFolder();
    const q = `mimeType = 'application/vnd.google-apps.folder' and trashed = false and '${escapeQueryVal(
      rootId
    )}' in parents`;
    const url = `${DRIVE_API}/files?q=${encodeURIComponent(
      q
    )}&orderBy=name&fields=files(id,name,createdTime,modifiedTime)&pageSize=100`;
    const res = await this._authFetch(url);
    const data = await res.json();
    return data.files || [];
  }

  async createFolder(name, parentId = null) {
    const clean = String(name || "").trim();
    if (!clean) throw new Error("フォルダ名を入力してください。");
    const rootId = await this.ensureRootFolder();
    const parent = parentId || rootId;
    const res = await this._authFetch(`${DRIVE_API}/files`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: clean,
        mimeType: "application/vnd.google-apps.folder",
        parents: [parent],
        appProperties: { app: "flashnotes", kind: "folder" },
      }),
    });
    return await res.json();
  }

  async renameFolder(folderId, newName) {
    const clean = String(newName || "").trim();
    if (!clean) throw new Error("フォルダ名を入力してください。");
    const res = await this._authFetch(`${DRIVE_API}/files/${encodeURIComponent(folderId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: clean }),
    });
    return await res.json();
  }

  async deleteFolder(folderId) {
    await this._authFetch(`${DRIVE_API}/files/${encodeURIComponent(folderId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trashed: true }),
    });
  }

  /* ---------------- Notebook CRUD ---------------- */

  async listNotebooks(folderId = "ALL") {
    const rootId = await this.ensureRootFolder();
    const conds = [
      "trashed = false",
      "mimeType != 'application/vnd.google-apps.folder'",
      "appProperties has { key='app' and value='flashnotes' }",
      "appProperties has { key='kind' and value='notebook' }",
    ];
    if (folderId === "UNFILED") {
      conds.push(`'${escapeQueryVal(rootId)}' in parents`);
    } else if (folderId && folderId !== "ALL") {
      conds.push(`'${escapeQueryVal(folderId)}' in parents`);
    }

    const url = `${DRIVE_API}/files?q=${encodeURIComponent(
      conds.join(" and ")
    )}&orderBy=modifiedTime desc&fields=files(id,name,parents,modifiedTime,appProperties,size)&pageSize=100`;
    const res = await this._authFetch(url);
    const data = await res.json();
    return (data.files || []).map((f) => ({
      id: f.id,
      title: f.appProperties?.title || f.name.replace(NOTEBOOK_EXTENSION, ""),
      folderId: (f.parents && f.parents[0]) || rootId,
      pageCount: Number(f.appProperties?.pageCount || 1),
      updatedAt: f.modifiedTime,
    }));
  }

  async saveNotebook({ fileId = null, title, folderId = null, notebookData }) {
    const rootId = await this.ensureRootFolder();
    const targetParent = folderId && folderId !== "ALL" && folderId !== "UNFILED" ? folderId : rootId;
    const cleanTitle = sanitizeFilename(title || notebookData?.title || "無題のノート");
    const fileName = `${cleanTitle}${NOTEBOOK_EXTENSION}`;
    const pageCount = Array.isArray(notebookData?.pages) ? notebookData.pages.length : 1;

    const payload = {
      ...notebookData,
      version: 2,
      title: cleanTitle,
      folderId: targetParent,
      updatedAt: new Date().toISOString(),
    };
    const jsonContent = JSON.stringify(payload);

    const metadata = {
      name: fileName,
      mimeType: "application/json",
      appProperties: {
        app: "flashnotes",
        kind: "notebook",
        title: cleanTitle.slice(0, 100),
        pageCount: String(pageCount),
      },
    };

    const boundary = `-------flashnotes_${Date.now().toString(36)}`;
    let method = "POST";
    let url = `${DRIVE_UPLOAD_API}/files?uploadType=multipart&fields=id,name,parents,modifiedTime,appProperties`;

    if (fileId) {
      method = "PATCH";
      // Query current parents cleanly if moving folders on update
      const curMetaRes = await this._authFetch(
        `${DRIVE_API}/files/${encodeURIComponent(fileId)}?fields=parents`
      );
      const curMeta = await curMetaRes.json();
      const prevParents = (curMeta.parents || []).join(",");
      let extra = "";
      if (targetParent && !(curMeta.parents || []).includes(targetParent)) {
        extra = `&addParents=${encodeURIComponent(targetParent)}`;
        if (prevParents) extra += `&removeParents=${encodeURIComponent(prevParents)}`;
      }
      url = `${DRIVE_UPLOAD_API}/files/${encodeURIComponent(
        fileId
      )}?uploadType=multipart&fields=id,name,parents,modifiedTime,appProperties${extra}`;
    } else {
      metadata.parents = [targetParent];
    }

    const body =
      `--${boundary}\r\n` +
      `Content-Type: application/json; charset=UTF-8\r\n\r\n` +
      `${JSON.stringify(metadata)}\r\n` +
      `--${boundary}\r\n` +
      `Content-Type: application/json; charset=UTF-8\r\n\r\n` +
      `${jsonContent}\r\n` +
      `--${boundary}--`;

    const res = await this._authFetch(url, {
      method,
      headers: {
        "Content-Type": `multipart/related; boundary="${boundary}"`,
      },
      body,
    });
    const saved = await res.json();
    return {
      id: saved.id,
      title: cleanTitle,
      folderId: (saved.parents && saved.parents[0]) || targetParent,
      pageCount,
      updatedAt: saved.modifiedTime || payload.updatedAt,
    };
  }

  async loadNotebook(fileId) {
    const metaRes = await this._authFetch(
      `${DRIVE_API}/files/${encodeURIComponent(fileId)}?fields=id,name,parents,modifiedTime,appProperties`
    );
    const meta = await metaRes.json();
    const mediaRes = await this._authFetch(
      `${DRIVE_API}/files/${encodeURIComponent(fileId)}?alt=media`
    );
    const json = await mediaRes.json();
    return {
      fileId: meta.id,
      folderId: (meta.parents && meta.parents[0]) || this.rootFolderId,
      updatedAt: meta.modifiedTime,
      data: json,
    };
  }

  async moveNotebook(fileId, newFolderId) {
    const rootId = await this.ensureRootFolder();
    const dest = newFolderId && newFolderId !== "ALL" && newFolderId !== "UNFILED" ? newFolderId : rootId;
    const curRes = await this._authFetch(
      `${DRIVE_API}/files/${encodeURIComponent(fileId)}?fields=parents`
    );
    const cur = await curRes.json();
    const prev = (cur.parents || []).join(",");
    const qs = new URLSearchParams({ addParents: dest, fields: "id,parents" });
    if (prev) qs.set("removeParents", prev);
    const res = await this._authFetch(
      `${DRIVE_API}/files/${encodeURIComponent(fileId)}?${qs.toString()}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      }
    );
    return await res.json();
  }

  async deleteNotebook(fileId) {
    await this._authFetch(`${DRIVE_API}/files/${encodeURIComponent(fileId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trashed: true }),
    });
  }

  async exportSvgToDrive(filename, svgString, folderId = null) {
    const rootId = await this.ensureRootFolder();
    const targetParent = folderId && folderId !== "ALL" && folderId !== "UNFILED" ? folderId : rootId;
    const clean = `${sanitizeFilename(filename.replace(/\.svg$/i, ""))}.svg`;
    const metadata = {
      name: clean,
      mimeType: "image/svg+xml",
      parents: [targetParent],
      appProperties: { app: "flashnotes", kind: "svg_export" },
    };
    const boundary = `-------flashnotes_svg_${Date.now().toString(36)}`;
    const body =
      `--${boundary}\r\n` +
      `Content-Type: application/json; charset=UTF-8\r\n\r\n` +
      `${JSON.stringify(metadata)}\r\n` +
      `--${boundary}\r\n` +
      `Content-Type: image/svg+xml; charset=UTF-8\r\n\r\n` +
      `${svgString}\r\n` +
      `--${boundary}--`;

    const res = await this._authFetch(
      `${DRIVE_UPLOAD_API}/files?uploadType=multipart&fields=id,name,webViewLink`,
      {
        method: "POST",
        headers: {
          "Content-Type": `multipart/related; boundary="${boundary}"`,
        },
        body,
      }
    );
    return await res.json();
  }
}
