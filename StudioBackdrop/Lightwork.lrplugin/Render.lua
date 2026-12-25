local LrExportSession = import "LrExportSession"
local LrFileUtils = import "LrFileUtils"
local LrPathUtils = import "LrPathUtils"
local LrTasks = import "LrTasks"

local Render = {}

function Render.errorText(message)
    -- Preserve UTF-8 and replace invalid bytes in platform-encoded SDK errors.
    local value = tostring(message)
    local parts, i = {}, 1
    while i <= #value do
        local a, b, c, d = value:byte(i, i + 3)
        local width = 0
        if a < 128 then
            width = 1
        elseif b and b >= 128 and b <= 191 then
            if a >= 194 and a <= 223 then
                width = 2
            elseif c and c >= 128 and c <= 191 then
                if a >= 224 and a <= 239 and (a ~= 224 or b >= 160) and (a ~= 237 or b <= 159) then
                    width = 3
                elseif a >= 240 and a <= 244 and (a ~= 240 or b >= 144) and (a ~= 244 or b <= 143)
                    and d and d >= 128 and d <= 191 then
                    width = 4
                end
            end
        end
        parts[#parts + 1] = width == 0 and "?" or value:sub(i, i + width - 1)
        i = i + math.max(1, width)
    end
    return table.concat(parts)
end

local function jsonString(value)
    return '"' .. value:gsub('[%z\1-\31\\"]', function(character)
        if character == '"' or character == '\\' then
            return '\\' .. character
        end
        return string.format("\\u%04x", character:byte())
    end) .. '"'
end

local function json(value)
    local kind = type(value)
    if kind == "string" then return jsonString(value) end
    if kind == "number" or kind == "boolean" then return tostring(value) end
    assert(kind == "table", "Unsupported handoff value")
    local parts = {}
    if value[1] ~= nil then
        for index, item in ipairs(value) do parts[index] = json(item) end
        return "[" .. table.concat(parts, ",") .. "]"
    end
    for key, item in pairs(value) do
        parts[#parts + 1] = jsonString(key) .. ":" .. json(item)
    end
    return "{" .. table.concat(parts, ",") .. "}"
end

function Render.publish(path, record)
    local staging = path .. ".tmp"
    local file = assert(io.open(staging, "wb"))
    local wrote, writeError = file:write(json(record))
    local closed, closeError = file:close()
    assert(wrote, writeError)
    assert(closed, closeError)
    assert(LrFileUtils.move(staging, path))
end

local function renderPhoto(photo, job, root, discarded)
    assert(LrFileUtils.exists(job.source) == "file", "Original file is unavailable")
    local scratch = LrPathUtils.child(root, "render-" .. job.index)
    assert(LrFileUtils.createAllDirectories(scratch))
    local session = LrExportSession {
        photosToExport = { photo },
        exportSettings = {
            LR_export_destinationType = "specificFolder",
            LR_export_destinationPathPrefix = scratch,
            LR_export_useSubfolder = false,
            LR_renamingTokensOn = false,
            LR_format = "TIFF",
            LR_export_colorSpace = "ProPhotoRGB",
            LR_export_bitDepth = 16,
            LR_tiff_compressionMethod = "compressionMethod_None",
            LR_size_doConstrain = false,
            LR_outputSharpeningOn = false,
            LR_useWatermark = false,
            LR_reimportExportedPhoto = false,
        },
    }
    local renderedPath
    for _, rendition in session:renditions() do
        local ok, pathOrMessage = rendition:waitForRender()
        assert(ok, pathOrMessage)
        renderedPath = pathOrMessage
    end
    if discarded() then return end
    assert(renderedPath and LrFileUtils.exists(renderedPath) == "file", "No TIFF was rendered")
    assert(LrFileUtils.move(renderedPath, job.input))
    Render.publish(LrPathUtils.child(LrPathUtils.child(root, "incoming"), job.index .. ".json"), job)
end

function Render.selection(photos, jobs, activeIndex, root)
    local failures = 0
    local function renderIndex(index)
        local job = jobs[index]
        local function discarded()
            return LrFileUtils.exists(LrPathUtils.child(root, "closed"))
                or LrFileUtils.exists(LrPathUtils.child(root, "discarded-" .. job.index))
        end
        if discarded() then return end
        local ok, message = LrTasks.pcall(renderPhoto, photos[index], job, root, discarded)
        if discarded() then
            LrTasks.pcall(LrFileUtils.delete, LrPathUtils.child(root, "render-" .. job.index))
            LrTasks.pcall(LrFileUtils.delete, job.input)
            LrTasks.pcall(LrFileUtils.delete,
                LrPathUtils.child(LrPathUtils.child(root, "incoming"), job.index .. ".json"))
        elseif not ok then
            failures = failures + 1
            Render.publish(LrPathUtils.child(LrPathUtils.child(root, "failures"), job.index .. ".json"), {
                version = 1,
                session_id = job.session_id,
                photo_id = job.photo_id,
                index = job.index,
                revision = job.revision,
                error = Render.errorText(message),
            })
        end
    end
    renderIndex(activeIndex)
    for index in ipairs(jobs) do
        if index ~= activeIndex then renderIndex(index) end
    end
    Render.publish(LrPathUtils.child(root, "done.json"), {
        version = 1,
        session_id = jobs[activeIndex].session_id,
        count = #jobs,
        failures = failures,
    })
end

return Render
