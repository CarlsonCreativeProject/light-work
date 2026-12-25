local LrApplication = import "LrApplication"
local LrDialogs = import "LrDialogs"
local LrFileUtils = import "LrFileUtils"
local LrPathUtils = import "LrPathUtils"
local LrPrefs = import "LrPrefs"
local LrTasks = import "LrTasks"
local Render = require "Render"
local Import = require "Import"
local SessionHost = {}
local activeSessions = {}

local function fallbackUuid()
    local prefix = string.format("%08x", os.time())
    local suffix = ("-xxxx-4xxx-yxxx-xxxxxxxxxxxx"):gsub("[xy]", function(marker)
        return string.format("%x", marker == "y" and math.random(8, 11) or math.random(0, 15))
    end)
    return prefix .. suffix
end

local function generateUuid()
    local imported, uuid = pcall(import, "LrUUID")
    if imported and uuid and uuid.generateUUID then
        return uuid.generateUUID():lower()
    end
    return fallbackUuid()
end

local function createSession()
    local temp = LrPathUtils.getStandardFilePath("temp")
    local id = generateUuid()
    for _ = 1, 32 do
        local root = LrPathUtils.child(temp, id)
        local ok, created = LrFileUtils.createAllDirectories(root)
        assert(ok, created)
        if created then return id, root end
        id = fallbackUuid()
    end
    error("Could not allocate a Light Work session directory")
end

local function shellArgument(value)
    if WIN_ENV then
        assert(not value:find('[%%!"\r\n]'), "Unsupported Windows launcher or session path")
        return '"' .. value .. '"'
    end
    return "'" .. value:gsub("'", "'\\''") .. "'"
end

local function findLauncher()
    local override = LrPrefs.prefsForPlugin().launcherPath
    if override and override ~= "" then return override end

    local executable = WIN_ENV and "Lightwork.exe" or "Lightwork"
    local packaged = LrPathUtils.child(_PLUGIN.path, executable)
    if LrFileUtils.exists(packaged) == "file" then return packaged end

    local workspace = LrPathUtils.parent(_PLUGIN.path)
    if WIN_ENV then
        packaged = LrPathUtils.child(LrPathUtils.child(workspace, "Lightwork"), executable)
        if LrFileUtils.exists(packaged) == "file" then return packaged end
    else
        for _, bundle in ipairs({"Light Work.app", "Lightwork.app"}) do
            local app = LrPathUtils.child(workspace, bundle)
            local directory = LrPathUtils.child(LrPathUtils.child(app, "Contents"), "MacOS")
            packaged = LrPathUtils.child(directory, executable)
            if LrFileUtils.exists(packaged) == "file" then return packaged end
        end
    end

    -- Honor a custom legacy launcher only when no Light Work bundle is available.
    local legacyOverride = LrPrefs.prefsForPlugin("com.carlsoncreative.studiobackdrop").launcherPath
    if type(legacyOverride) == "string" and legacyOverride ~= ""
        and LrFileUtils.exists(legacyOverride) == "file" then
        return legacyOverride
    end

    local venv = LrPathUtils.child(workspace, ".venv")
    local bin = LrPathUtils.child(venv, WIN_ENV and "Scripts" or "bin")
    local python = LrPathUtils.child(bin, WIN_ENV and "python.exe" or "python")
    local desktop = LrPathUtils.child(LrPathUtils.child(workspace, "app"), "desktop.py")
    if LrFileUtils.exists(desktop) == "file" then return python, desktop end
end

local function launchCommand(launcher, script, root, catalogPath, token)
    local command = shellArgument(launcher)
    if script then command = command .. " " .. shellArgument(script) end
    command = command .. " --session " .. shellArgument(root)
    if token then
        command = command .. " --catalog " .. shellArgument(catalogPath)
            .. " --token " .. shellArgument(token)
    end
    if WIN_ENV then return '"' .. command .. '"' end
    if not script and (launcher:match("^/.*%.app/Contents/MacOS/Lightwork$")
        or launcher:match("^/.*%.lrplugin/Lightwork$")) then
        -- Launch the physical bundle so the Dock uses its app icon.
        return "/bin/zsh -fc " .. shellArgument('exec "${1:A}" "${@:2}"')
            .. " lightwork-launch " .. command
    end
    return command
end

local function run(root, sessionId, jobs, photos, command, token)
    local running = true
    activeSessions[root] = true
    LrTasks.startAsyncTask(function()
        local ok, status = LrTasks.pcall(LrTasks.execute, command)
        running = false
        activeSessions[root] = nil
        if not ok or status ~= 0 then
            LrDialogs.message("Light Work", "The desktop launcher reported an error.", "critical")
        end
    end)
    LrTasks.startAsyncTask(function()
        if token then
            local ready = LrPathUtils.child(root, "host-" .. token .. ".ready")
            while running and not LrFileUtils.exists(ready) do LrTasks.sleep(0.25) end
        end
        Import.run(root, sessionId, jobs, photos, function() return running end, token)
    end)
end

local function writeBinding(root, catalogPath, jobs)
    local fields = {"1", catalogPath}
    for _, job in ipairs(jobs) do
        fields[#fields + 1] = job.photo_id
        fields[#fields + 1] = job.source
    end
    local path = LrPathUtils.child(root, "host-session")
    local staging = path .. ".tmp"
    local file = assert(io.open(staging, "wb"))
    local wrote, writeError = file:write(table.concat(fields, "\0") .. "\0")
    local closed, closeError = file:close()
    assert(wrote, writeError)
    assert(closed, closeError)
    assert(LrFileUtils.move(staging, path))
end

function SessionHost.start()
    local catalog = LrApplication.activeCatalog()
    local active = catalog:getTargetPhoto()
    if not active then
        LrDialogs.message("Light Work", "Select one or more photos first.", "info")
        return
    end
    local photos = catalog:getTargetPhotos()
    local launcher, script = findLauncher()
    if not launcher or LrFileUtils.exists(launcher) ~= "file" then
        LrDialogs.message("Light Work", "The Light Work desktop launcher is missing.", "critical")
        return
    end

    local catalogPath = catalog:getPath()
    local sessionId, root = createSession()
    local jobs = {}
    local activeIndex
    for index, photo in ipairs(photos) do
        local photoId = tostring(photo.localIdentifier)
        local isCopy = photo:getRawMetadata("isVirtualCopy")
        jobs[index] = {
            version = 1,
            session_id = sessionId,
            catalog_id = catalogPath,
            photo_id = photoId,
            copy_id = isCopy and photoId or "original",
            index = index - 1,
            source = photo:getRawMetadata("path"),
            input = LrPathUtils.child(LrPathUtils.child(root, "input"), (index - 1) .. ".tif"),
            revision = 1,
        }
        if photo.localIdentifier == active.localIdentifier then activeIndex = index end
    end
    assert(activeIndex, "The active photo is missing from the Lightroom selection")
    local command = launchCommand(launcher, script, root)
    for _, name in ipairs({ "input", "incoming", "jobs", "failures", "import_requests", "import_receipts" }) do
        assert(LrFileUtils.createAllDirectories(LrPathUtils.child(root, name)))
    end
    Render.publish(LrPathUtils.child(root, "session.json"), {
        version = 1,
        session_id = sessionId,
        catalog_id = catalogPath,
        background_default = "cleanup",
        active_index = activeIndex - 1,
        selection = jobs,
    })
    writeBinding(root, catalogPath, jobs)
    run(root, sessionId, jobs, photos, command)
    return Render.selection(photos, jobs, activeIndex, root)
end

local function readBinding(root, catalogPath)
    local file = io.open(LrPathUtils.child(root, "host-session"), "rb")
    if not file then return nil end
    local data = file:read(1048577)
    file:close()
    if not data or #data > 1048576 or data:sub(-1) ~= "\0" then return nil end
    local fields = {}
    for field in data:gmatch("([^%z]*)%z") do fields[#fields + 1] = field end
    if fields[1] ~= "1" or fields[2] ~= catalogPath or #fields < 4 or #fields % 2 ~= 0 then
        return nil
    end
    local jobs = {}
    local sessionId = LrPathUtils.leafName(root)
    for i = 3, #fields, 2 do
        if not fields[i]:match("^%d+$") or fields[i + 1] == "" then return nil end
        jobs[#jobs + 1] = {
            session_id = sessionId, catalog_id = catalogPath, photo_id = fields[i],
            source = fields[i + 1],
        }
    end
    return jobs
end

function SessionHost.resume()
    local catalog = LrApplication.activeCatalog()
    local catalogPath = catalog:getPath()
    local temp = LrPathUtils.getStandardFilePath("temp")
    local candidates = {}
    for root in LrFileUtils.directoryEntries(temp) do
        local id = LrPathUtils.leafName(root)
        if #id == 36 and id:match("^[0-9a-f%-]+$") and not activeSessions[root]
            and LrFileUtils.exists(LrPathUtils.child(root, "session.json"))
            and not LrFileUtils.exists(LrPathUtils.child(root, "closed")) then
            local jobs = readBinding(root, catalogPath)
            if jobs then candidates[#candidates + 1] = {root = root, id = id, jobs = jobs} end
        end
    end
    if #candidates == 0 then
        LrDialogs.message("Light Work", "No interrupted session for this catalog.", "info")
        return
    end
    local launcher, script = findLauncher()
    if not launcher or LrFileUtils.exists(launcher) ~= "file" then
        LrDialogs.message("Light Work", "The Light Work desktop launcher is missing.", "critical")
        return
    end
    table.sort(candidates, function(a, b) return a.id < b.id end)
    for _, candidate in ipairs(candidates) do
        local label = LrPathUtils.leafName(candidate.jobs[1].source)
        local answer = LrDialogs.confirm("Recover Light Work Session",
            string.format("%s · %d photos · %s", label, #candidate.jobs, candidate.id),
            "Recover", "Skip")
        if answer == "ok" then
            if activeSessions[candidate.root] or LrApplication.activeCatalog():getPath() ~= catalogPath then
                return
            end
            local byId, photos = {}, {}
            for _, photo in ipairs(catalog:getAllPhotos()) do
                byId[tostring(photo.localIdentifier)] = photo
            end
            for index, job in ipairs(candidate.jobs) do
                local photo = byId[job.photo_id]
                if photo and photo:getRawMetadata("path") == job.source then photos[index] = photo end
            end
            local token = generateUuid()
            local command = launchCommand(launcher, script, candidate.root, catalogPath, token)
            return run(candidate.root, candidate.id, candidate.jobs, photos, command, token)
        end
    end
end

return SessionHost
