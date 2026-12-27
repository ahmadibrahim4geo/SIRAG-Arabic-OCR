; Inno Setup 6 Script — SIRAG Arabic OCR v2.0.0 (Installable & Cleanly Uninstallable Windows Setup)
; Publisher: Ahmad Ibrahim — SIRAG Scientific Ecosystem

#define MyAppName "SIRAG Arabic OCR"
#define MyAppNameAr "سِرَاج — القارئ العربي الذكي"
#define MyAppVersion "2.0.0"
#define MyAppPublisher "Ahmad Ibrahim"
#define MyAppURL "https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR"
#define MyAppExeName "SIRAG-Arabic-OCR.exe"
#define MySourceDir "..\dist\SIRAG-Arabic-OCR"

[Setup]
AppId={{8F3B4D12-5C2A-4F8E-9A7B-1D6E920C5A20}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
AppCopyright=Copyright (C) 2026 Ahmad Ibrahim — SIRAG Scientific Ecosystem
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
LicenseFile=..\LICENSE
; Per-user installation avoids UAC elevation friction while still registering natively in Windows Apps & Features
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\SIRAG_Arabic_OCR_Installer
OutputBaseFilename=SIRAG-Arabic-OCR-Setup-{#MyAppVersion}
SetupIconFile=sirag_ocr.ico
WizardStyle=modern
WizardImageFile=wizard_side.bmp
WizardSmallImageFile=wizard_small.bmp
WizardImageStretch=no
Compression=lzma2/max
SolidCompression=yes
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName} {#MyAppVersion}
CloseApplications=yes
RestartApplications=no
VersionInfoVersion=2.0.0.0
VersionInfoCompany=Ahmad Ibrahim — SIRAG Scientific Ecosystem
VersionInfoDescription=SIRAG Arabic OCR Setup Installer
VersionInfoProductName=SIRAG Arabic OCR
VersionInfoProductVersion=2.0.0.0

[Languages]
Name: "arabic"; MessagesFile: "compiler:Languages\Arabic.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
arabic.LaunchAfterInstall=تشغيل {#MyAppName} الآن
english.LaunchAfterInstall=Launch {#MyAppName} now
arabic.CreateDesktopIcon=إنشاء اختصار على سطح المكتب
english.CreateDesktopIcon=Create a desktop shortcut
arabic.UninstallShortcut=إلغاء تثبيت {#MyAppName}
english.UninstallShortcut=Uninstall {#MyAppName}

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"; Comment: "{#MyAppNameAr}"
Name: "{group}\{cm:UninstallShortcut}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"; Comment: "{#MyAppNameAr}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchAfterInstall}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\_internal\__pycache__"
Type: filesandordirs; Name: "{app}\logs"
Type: dirifempty; Name: "{app}"
