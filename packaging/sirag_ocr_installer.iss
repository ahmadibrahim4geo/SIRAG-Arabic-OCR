; Inno Setup 6 Script — SIRAG Arabic OCR v3.0.0 (Modern Branded Setup with Clean Auto-Upgrade)
; Developer: Ahmad Ibrahim — SIRAG Scientific Ecosystem

#define MyAppName "SIRAG Arabic OCR"
#define MyAppNameAr "سِرَاج للتعرف الضوئي العربي"
#define MyAppVersion "3.0.0"
#define MyAppPublisher "Ahmad Ibrahim (أحمد إبراهيم)"
#define MyAppURL "https://ahmadibrahim4geo.github.io/SIRAG-Arabic-OCR/"
#define MyAppGitHub "https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR"
#define MyAppHuggingFace "https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR"
#define MyAppExeName "SIRAG-Arabic-OCR.exe"
#define MyAppId "{8F3B4D12-5C2A-4F8E-9A7B-1D6E920C5A20}"
#define MySourceDir "..\dist\SIRAG-Arabic-OCR"

[Setup]
AppId={{8F3B4D12-5C2A-4F8E-9A7B-1D6E920C5A20}
AppName={#MyAppNameAr} ({#MyAppName})
AppVersion={#MyAppVersion}
AppVerName={#MyAppNameAr} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppGitHub}
AppUpdatesURL={#MyAppGitHub}/releases
AppCopyright=Copyright (C) 2026 Ahmad Ibrahim — SIRAG Scientific Ecosystem (Apache-2.0)
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
LicenseFile=..\LICENSE
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\SIRAG_Arabic_OCR_Installer
OutputBaseFilename=SIRAG-Arabic-OCR-Setup-{#MyAppVersion}
SetupIconFile=sirag_ocr.ico
WizardStyle=modern
WizardSizePercent=115
WizardResizable=no
WizardImageFile=wizard_side.bmp
WizardSmallImageFile=wizard_small.bmp
WizardImageStretch=yes
WizardImageAlphaFormat=none
DisableWelcomePage=no
DisableDirPage=no
DisableProgramGroupPage=yes
Compression=lzma2/max
SolidCompression=yes
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName} {#MyAppVersion}
CloseApplications=yes
CloseApplicationsFilter=*.exe,*.dll
RestartApplications=no
VersionInfoVersion=3.0.0.0
VersionInfoCompany=Ahmad Ibrahim — SIRAG Scientific Ecosystem
VersionInfoDescription=SIRAG Arabic OCR v3.0.0 Setup Installer
VersionInfoProductName=SIRAG Arabic OCR
VersionInfoProductVersion=3.0.0.0

[Languages]
Name: "arabic"; MessagesFile: "compiler:Languages\Arabic.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
arabic.SetupWindowTitle=مثبّت {#MyAppNameAr} — الإصدار {#MyAppVersion}
arabic.WelcomeLabel1=مرحباً بك في مثبّت {#MyAppNameAr} {#MyAppVersion}
arabic.WelcomeLabel2=سيقوم هذا المعالج بتثبيت {#MyAppNameAr} الإصدار {#MyAppVersion} على جهازك (مع جميع نماذج الذكاء الاصطناعي الثمانية المدمجة للعمل أوفلاين 100%).%n%nتطوير: أحمد إبراهيم — منظومة سِرَاج العلمية.%n%nفي حال وجود إصدار سابق على جهازك، سيتم إزالته تلقائياً من جذوره وتثبيت الإصدار الجديد بنظافة تامة.
arabic.FinishedHeadingLabel=اكتمل تثبيت {#MyAppNameAr} {#MyAppVersion} بنجاح
arabic.FinishedLabel=تم تثبيت {#MyAppNameAr} الإصدار {#MyAppVersion} بنجاح على جهازك وهو جاهز للعمل أوفلاين فوراً.
english.SetupWindowTitle={#MyAppName} v{#MyAppVersion} Setup
english.WelcomeLabel1=Welcome to {#MyAppName} v{#MyAppVersion}
english.WelcomeLabel2=This wizard will install {#MyAppName} v{#MyAppVersion} with all 8 embedded offline ONNX models.%n%nDeveloped by Ahmad Ibrahim — SIRAG Scientific Ecosystem.%n%nIf a previous version is detected, it will be cleanly removed from its roots before installing v{#MyAppVersion}.

[CustomMessages]
arabic.LaunchAfterInstall=تشغيل {#MyAppNameAr} الآن
english.LaunchAfterInstall=Launch {#MyAppName} now
arabic.CreateDesktopIcon=إنشاء اختصار على سطح المكتب
english.CreateDesktopIcon=Create a desktop shortcut
arabic.UninstallShortcut=إلغاء تثبيت {#MyAppNameAr}
english.UninstallShortcut=Uninstall {#MyAppName}
arabic.VisitProjectPage=زيارة صفحة المشروع على GitHub
english.VisitProjectPage=Visit project page on GitHub
arabic.UpgradeNotice=تم اكتشاف إصدار سابق (%s) على جهازك — سيتم إلغاء تثبيته ومسح ملفاته القديمة بالكامل قبل تثبيت الإصدار {#MyAppVersion}.
english.UpgradeNotice=Previous version (%s) detected — it will be completely uninstalled and cleaned before installing v{#MyAppVersion}.
arabic.CleaningOldStatus=جاري إزالة الإصدار السابق بالكامل وتنظيف الملفات القديمة...
english.CleaningOldStatus=Removing previous version and cleaning old files...

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"; Comment: "{#MyAppNameAr} {#MyAppVersion}"
Name: "{group}\{cm:UninstallShortcut}"; Filename: "{uninstallexe}"; IconFilename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"; Comment: "{#MyAppNameAr} {#MyAppVersion}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchAfterInstall}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\logs"
Type: filesandordirs; Name: "{app}"

[Code]
const
  UninstallSubKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{8F3B4D12-5C2A-4F8E-9A7B-1D6E920C5A20}_is1';

var
  PrevUninstallStr: string;
  PrevInstallDir: string;
  PrevVersionStr: string;

procedure DetectPreviousInstallation();
var
  RootKey: Integer;
begin
  PrevUninstallStr := '';
  PrevInstallDir := '';
  PrevVersionStr := '';

  RootKey := HKEY_CURRENT_USER;
  if not RegQueryStringValue(RootKey, UninstallSubKey, 'UninstallString', PrevUninstallStr) then
  begin
    RootKey := HKEY_LOCAL_MACHINE;
    if not RegQueryStringValue(RootKey, UninstallSubKey, 'UninstallString', PrevUninstallStr) then
      Exit;
  end;

  RegQueryStringValue(RootKey, UninstallSubKey, 'InstallLocation', PrevInstallDir);
  RegQueryStringValue(RootKey, UninstallSubKey, 'DisplayVersion', PrevVersionStr);
  if PrevVersionStr = '' then
    PrevVersionStr := 'سابق';
end;

function InitializeSetup(): Boolean;
begin
  DetectPreviousInstallation();
  Result := True;
end;

procedure InitializeWizard();
begin
  // Apply clean SIRAG emerald & parchment visual touches to the Inno Setup 6 Modern Wizard
  WizardForm.Color := $00E8F1F4;            // BGR for #F4F1E8 Warm Parchment
  WizardForm.MainPanel.Color := $00282F06;  // BGR for #062F28 Deep Emerald Header
  WizardForm.PageNameLabel.Font.Color := $004BB9E7;        // BGR for #E7B94B Light Gold
  WizardForm.PageNameLabel.Font.Style := [fsBold];
  WizardForm.PageDescriptionLabel.Font.Color := $00E9F5F8; // BGR for #F8F5E9 Ivory Cream
  WizardForm.WelcomeLabel1.Font.Color := $00282F06;        // Deep Emerald
  WizardForm.WelcomeLabel1.Font.Style := [fsBold];
  WizardForm.FinishedHeadingLabel.Font.Color := $002C4D0B; // Forest Green
  WizardForm.FinishedHeadingLabel.Font.Style := [fsBold];

  if PrevUninstallStr <> '' then
  begin
    WizardForm.WelcomeLabel2.Caption :=
      WizardForm.WelcomeLabel2.Caption + #13#10 + #13#10 +
      '★ ' + Format(CustomMessage('UpgradeNotice'), [PrevVersionStr]);
  end;
end;

procedure CleanRemovePreviousVersion();
var
  UninstExe: string;
  ResultCode: Integer;
  TargetDir: string;
begin
  // 1. Run registered uninstaller silently if a previous version is registered
  if PrevUninstallStr <> '' then
  begin
    WizardForm.StatusLabel.Caption := CustomMessage('CleaningOldStatus');
    UninstExe := RemoveQuotes(PrevUninstallStr);
    if FileExists(UninstExe) then
    begin
      Exec(UninstExe, '/VERYSILENT /NORESTART /SUPPRESSMSGBOXES', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
      Sleep(600);
    end;
  end;

  // 2. Remove any leftover files/models from the old installation directory from its roots
  if (PrevInstallDir <> '') and DirExists(PrevInstallDir) then
  begin
    DelTree(PrevInstallDir, True, True, True);
  end;

  // 3. Also ensure the chosen destination directory has zero stale _internal or old binaries
  TargetDir := ExpandConstant('{app}');
  if DirExists(TargetDir) then
  begin
    if DirExists(AddBackslash(TargetDir) + '_internal') then
      DelTree(AddBackslash(TargetDir) + '_internal', True, True, True);
    if FileExists(AddBackslash(TargetDir) + '{#MyAppExeName}') then
      DeleteFile(AddBackslash(TargetDir) + '{#MyAppExeName}');
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then
  begin
    CleanRemovePreviousVersion();
  end;
end;
