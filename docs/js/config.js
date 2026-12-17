/**
 * Runtime configuration for FlashNotes Studio (GitHub Pages + Google Drive).
 */

export const DEFAULT_GOOGLE_CLIENT_ID =
  "41684864483-4os7epcqr6p0s2a95erdbss39hodad1p.apps.googleusercontent.com";

export const GOOGLE_DRIVE_SCOPES =
  "https://www.googleapis.com/auth/drive.file https://www.googleapis.com/auth/userinfo.email";

export const APP_ROOT_FOLDER_NAME = "FlashNotes";
export const NOTEBOOK_EXTENSION = ".flashnotes.json";
export const STORAGE_KEYS = {
  theme: "flashnotes_theme",
  clientId: "flashnotes_gdrive_client_id",
  authSession: "flashnotes_gdrive_session",
  userEmail: "flashnotes_gdrive_email",
  activeNotebookId: "flashnotes_active_notebook_id",
  activeFolderId: "flashnotes_active_folder_id",
  eraserSize: "flashnotes_eraser_size",
};
